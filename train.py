import argparse
import json
from pathlib import Path

import yaml
from datasets import Dataset
from datasets.fingerprint import Hasher
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from sft_data import load_sft_tokenizer, selected_examples


class SFTTrainer(Trainer):
    def __init__(self, *args, use_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_cache = use_cache

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 只控制 loss 的前向，让模型配置和生成配置保留原来的缓存设置。
        if self.use_cache is not None:
            inputs = {**inputs, "use_cache": self.use_cache}
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )


def apply_overrides(config, overrides):
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        path = key.split(".")
        if not separator or not all(path):
            raise ValueError(f"--set 需要 KEY=VALUE，收到 {override!r}")

        section = config
        for name in path[:-1]:
            section = section.get(name)
            if not isinstance(section, dict):
                raise ValueError(f"找不到配置路径 {key!r}")
        if (
            len(path) == 1
            and key not in config
            and key
            not in {
                "model_name_or_path",
                "tokenizer_name_or_path",
                "resume_from_checkpoint",
            }
        ):
            raise ValueError(f"未知配置项 {key!r}")

        # JSON 解析数字、布尔值和 null，普通模型 ID、路径和 no 保留为字符串。
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        section[path[-1]] = value


def tokenized_examples(**kwargs):
    for _, example in selected_examples(**kwargs):
        yield example


def training_samples(tokenizer, data):
    kwargs = {"tokenizer": tokenizer, **data}
    fingerprint = None
    if kwargs.get("local_path"):
        path = Path(kwargs["local_path"]).resolve()
        kwargs["local_path"] = path
        info = path.stat()
        # 同一路径的本地数据更新后，重新分词。
        fingerprint = Hasher.hash(
            (selected_examples, kwargs, info.st_ino, info.st_mtime_ns, info.st_size)
        )
    return Dataset.from_generator(
        tokenized_examples, gen_kwargs=kwargs, fingerprint=fingerprint
    )


def train(config):
    training = config["training"].copy()
    attn_implementation = training.pop("attn_implementation", None)
    use_cache = training.pop("use_cache", None)
    if use_cache is not None and not isinstance(use_cache, bool):
        raise ValueError("training.use_cache 必须是 true、false 或 null")
    args = TrainingArguments(**training)
    if args.process_index == 0:
        # 只修改日志副本，训练仍使用传入的配置。
        display_config = {**config, "training": config["training"].copy()}
        for key in ("hub_token", "push_to_hub_token"):
            if display_config["training"].get(key):
                display_config["training"][key] = "<redacted>"
        formatted = yaml.safe_dump(display_config, allow_unicode=True, sort_keys=False)
        print(f"本次训练配置\n{formatted}", end="", flush=True)

    set_seed(args.seed)

    resume_from = config.get("resume_from_checkpoint")
    model_path = resume_from or config["model_name_or_path"]
    tokenizer, turn_end_id = load_sft_tokenizer(config)
    model_kwargs = {}
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.config.pad_token_id = model.generation_config.pad_token_id = (
        tokenizer.pad_token_id
    )
    if turn_end_id is not None:
        # 保存模型时也将对话结束符加入生成配置。
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        model.generation_config.eos_token_id = list(
            dict.fromkeys(
                token_id for token_id in [*eos_ids, turn_end_id] if token_id is not None
            )
        )

    data = config["dataset"].copy()
    validation_ratio = data.pop("validation_ratio", 0)
    with args.main_process_first(desc="prepare SFT dataset"):
        samples = training_samples(tokenizer, data)
        train_data, eval_data = samples, None
        if validation_ratio:
            partitions = samples.train_test_split(
                test_size=validation_ratio, seed=args.seed
            )
            train_data, eval_data = partitions["train"], partitions["test"]

    if args.should_log:
        print(
            f"训练样本 {len(train_data)} 条，验证样本 {len(eval_data) if eval_data is not None else 0} 条"
        )

    trainer = SFTTrainer(
        model=model,
        args=args,
        use_cache=use_cache,
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        # 复用动态 padding，labels 已经按对话角色生成，padding 一律使用 -100。
        data_collator=DataCollatorForTokenClassification(
            tokenizer, label_pad_token_id=-100
        ),
    )
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对 Hugging Face 因果语言模型进行 SFT")
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖 YAML 配置，可重复使用，例如 --set dataset.subset=code",
    )
    cli_args = parser.parse_args()
    with cli_args.config.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    try:
        apply_overrides(config, cli_args.overrides)
    except ValueError as error:
        parser.error(str(error))
    train(config)
