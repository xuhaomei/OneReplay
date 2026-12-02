import hashlib
import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from precompute_qwen3_input_moments import projection_groups
from train import SFTTrainer, load_training_config, train, training_parser


TRACE_STATE = "trace_regularization.json"


def load_moment(path, width, expected_count, digest):
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["mom2.mom2"]
        count = archive["mom2.count"]
    if matrix.shape != (width, width) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError(f"二阶矩的形状、类型或数值无效：{path}")
    if count.shape != () or not np.issubdtype(count.dtype, np.integer) or count.item() != expected_count:
        raise ValueError(f"二阶矩的 token 数与 manifest 不一致：{path}")

    digest.update(memoryview(np.ascontiguousarray(matrix)).cast("B"))
    moment = torch.from_numpy(matrix).div_(expected_count)
    return (moment + moment.T).mul_(0.5)


class DenseTrace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, reference, moment):
        ctx.save_for_backward(weight, reference, moment)
        with torch.autocast(device_type=weight.device.type, enabled=False):
            delta = weight.float() - reference
            return torch.dot((delta @ moment).flatten(), delta.flatten())

    @staticmethod
    def backward(ctx, grad_output):
        weight, reference, moment = ctx.saved_tensors
        # Recompute the product so the forward does not retain a dense delta for every projection.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            gradient = (weight.float() - reference) @ moment
            gradient = gradient * (2 * grad_output)
        return gradient.to(weight.dtype), None, None


@dataclass(frozen=True)
class ProjectionTrace:
    module: torch.nn.Linear
    reference: torch.Tensor
    moment: torch.Tensor
    factorized: bool
    scale: float

    def loss(self):
        weight = self.module.weight
        if self.factorized:
            with torch.autocast(device_type=weight.device.type, enabled=False):
                penalty = ((weight.float() - self.reference) @ self.moment).square().sum()
        else:
            penalty = DenseTrace.apply(weight, self.reference, self.moment)
        return self.scale * penalty


def load_trace_terms(model, moments_dir, manifest, rank, normalization):
    mapping = manifest["module_to_covariance"]
    groups = projection_groups(model)
    expected_names = {name for _, _, names, _, _ in groups for name in names}
    if mapping.keys() != expected_names:
        raise ValueError("二阶矩 manifest 必须覆盖训练模型的所有 attention 和 MLP 投影")
    count = manifest["token_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("二阶矩 manifest 的 token_count 必须是正整数")

    terms = []
    moment_digest = hashlib.sha256()
    revision = model.config._commit_hash
    reference_digest = hashlib.sha256() if revision is None else None
    for _, _, names, representative, width in groups:
        # The collector writes a flat archive and stores absolute paths in its manifest.
        filenames = {Path(mapping[name]["cache_file"]).name for name in names}
        if len(filenames) != 1 or any(mapping[name]["input_dim"] != width for name in names):
            raise ValueError(f"二阶矩文件映射或输入维度不一致：{names}")
        moment = load_moment(moments_dir / filenames.pop(), width, count, moment_digest)
        factorized = rank is not None and rank < width
        if factorized:
            eigenvalues, eigenvectors = torch.linalg.eigh(moment)
            moment = eigenvectors[:, -rank:] * eigenvalues[-rank:].clamp_min(0).sqrt()
            del eigenvectors, eigenvalues
        moment = moment.to(representative.weight.device)
        for name in names:
            module = model.get_submodule(name)
            weight = module.weight.detach()
            if reference_digest is not None:
                reference_digest.update(memoryview(weight.cpu().contiguous().view(torch.uint8).numpy()).cast("B"))
            reference = weight.to(dtype=torch.float32, copy=True)
            scale = 1 / module.out_features if normalization == "output-dim" else 1.0
            terms.append(ProjectionTrace(module, reference, moment, factorized, scale))
    return terms, {
        "moment_sha256": moment_digest.hexdigest(),
        "reference_sha256": None if reference_digest is None else reference_digest.hexdigest(),
    }


class TraceTrainer(SFTTrainer):
    def __init__(self, *, moments_dir, manifest, trace_settings, saved_trace_state, **kwargs):
        super().__init__(**kwargs)
        if self.is_deepspeed_enabled or self.is_fsdp_enabled or self.is_tp_enabled or self.use_apex:
            raise ValueError("trace SFT 使用单设备或 DDP 的完整权重，请关闭 DeepSpeed、FSDP、TP 和 Apex")

        self.trace_weight = trace_settings["lambda"]
        self.trace_terms, hashes = load_trace_terms(
            self.model, moments_dir, manifest, trace_settings["rank"], trace_settings["normalization"],
        )
        self.trace_state = {
            "settings": trace_settings,
            "model_revision": self.model.config._commit_hash,
            **hashes,
        }
        if saved_trace_state is not None and saved_trace_state != self.trace_state:
            raise ValueError("checkpoint 的二阶矩或参考权重与本次训练不一致")
        self.trace_sum = torch.zeros((), device=self.args.device)
        self.trace_steps = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch,
        )
        if not model.training or not self.accelerator.sync_gradients:
            return result

        trace = sum(term.loss() for term in self.trace_terms)
        self.trace_sum.add_(trace.detach())
        self.trace_steps += 1
        # Trainer 4.57 scales this microbatch loss unless the model handles the accumulated token count.
        scale = self.current_gradient_accumulation_steps if (
            not self.model_accepts_loss_kwargs or num_items_in_batch is None
        ) else 1
        penalty = trace * (self.trace_weight * scale)
        if return_outputs:
            loss, outputs = result
            return loss + penalty, outputs
        return result + penalty

    def log(self, logs, start_time=None):
        if "loss" in logs and self.trace_steps:
            logs = {**logs, "trace_penalty": self.trace_sum.item() / self.trace_steps}
            self.trace_sum.zero_()
            self.trace_steps = 0
        super().log(logs, start_time)

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        if self.args.should_save:
            path = Path(output_dir or self.args.output_dir) / TRACE_STATE
            path.write_text(json.dumps(self.trace_state, indent=2) + "\n", encoding="utf-8")


def main():
    parser = training_parser("使用数学投影输入的二阶矩做 trace 正则化的 code SFT")
    parser.add_argument("--moments-dir", required=True, type=Path, help="包含 manifest.json 和 NPZ 矩阵的目录")
    parser.add_argument("--trace-lambda", required=True, type=float, help="trace 正则项系数，须为正数")
    parser.add_argument("--trace-rank", type=int, help="保留每份二阶矩的前 r 个特征方向，省略时用完整矩阵")
    parser.add_argument("--trace-normalization", choices=("output-dim", "none"), default="output-dim",
                        help="默认各投影的 trace 按输出维度归一化")
    args = parser.parse_args()
    if not math.isfinite(args.trace_lambda) or args.trace_lambda <= 0:
        parser.error("--trace-lambda 必须是有限正数")
    if args.trace_rank is not None and args.trace_rank <= 0:
        parser.error("--trace-rank 必须是正整数")
    config = load_training_config(parser, args)
    if config["dataset"]["subset"] != "code":
        parser.error("trace SFT 需要设置 dataset.subset=code")

    manifest_bytes = (args.moments_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format_version") != 2:
        parser.error("--moments-dir 需要 precompute_qwen3_input_moments.py 导出的 v2 manifest")
    reference_model = config["model_name_or_path"]
    if manifest["model"] != reference_model:
        parser.error(f"model_name_or_path 必须与二阶矩的参考模型一致：{manifest['model']}")
    trace_settings = {
        "reference_model": reference_model,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "lambda": args.trace_lambda,
        "rank": args.trace_rank,
        "normalization": args.trace_normalization,
    }
    resume = config.get("resume_from_checkpoint")
    saved_trace_state = None
    revision = manifest.get("model_revision")
    if resume:
        state_path = Path(resume) / TRACE_STATE
        if not state_path.is_file():
            parser.error(f"续跑需要原 trace 训练 checkpoint 的 {TRACE_STATE}：{state_path}")
        saved_trace_state = json.loads(state_path.read_text(encoding="utf-8"))
        if saved_trace_state["settings"] != trace_settings:
            parser.error("续跑需要沿用原 checkpoint 的二阶矩 manifest、参考模型、lambda、rank 和归一化")
        revision = saved_trace_state["model_revision"]

    def load_reference_model(_model_path, **kwargs):
        # Trainer loads the resumed training weights after TraceTrainer saves the initial reference.
        return AutoModelForCausalLM.from_pretrained(reference_model, revision=revision, **kwargs)

    training = config["training"]
    if training.get("gradient_checkpointing"):
        checkpointing = dict(training.get("gradient_checkpointing_kwargs") or {})
        if checkpointing.setdefault("use_reentrant", False):
            parser.error("trace SFT 的梯度检查点需要 use_reentrant=false")
        training["gradient_checkpointing_kwargs"] = checkpointing
    train(
        config,
        model_loader=load_reference_model,
        trainer_factory=partial(
            TraceTrainer, moments_dir=args.moments_dir, manifest=manifest,
            trace_settings=trace_settings, saved_trace_state=saved_trace_state,
        ),
    )


if __name__ == "__main__":
    main()
