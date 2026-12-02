#!/usr/bin/env python3
"""Compute Qwen3-1.7B-Base input second moments in one pass over a corpus."""

import argparse
import json
import os
from contextlib import contextmanager
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm


MODEL_ID = "outputs/qwen3-loopres-math-full-16k"
WIKIPEDIA_ID = "wikimedia/wikipedia"
WIKIPEDIA_CONFIG = "20231101.en"
LOOPRES_ID = "oahzxl/LoopRes-Qwen3-SFT"
LOOPRES_CONFIG = "Qwen3-8B"
DOCUMENT_WINDOW_SIZE = 32
LOOPRES_TEXT = Template(
    "${question}\n\n"
    r"Please reason step by step, and put your final answer within \boxed{}."
    "\n\n${generation}"
)
INPUT_GROUPS = {
    "attn_qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "attn_o": ("self_attn.o_proj",),
    "mlp_gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp_down": ("mlp.down_proj",),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="wikipedia", help=f"wikipedia, {LOOPRES_ID}, or a local JSON/JSONL file")
    parser.add_argument("--text-field", default="text", help="Field containing the raw text in a local file")
    parser.add_argument(
        "--max-documents", type=int,
        help="Maximum selected samples in dataset order, after filtering (default: 340000 for Wikipedia, all otherwise)",
    )
    parser.add_argument(
        "--max-seq-length", type=int,
        help="Maximum context length. Longer LoopRes samples are skipped (default: 32768 for LoopRes math, 2048 otherwise).",
    )
    parser.add_argument(
        "--batch-tokens", type=int, default=4096,
        help="Padded token budget per batch (default: 4096). A longer LoopRes sample runs by itself.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument(
        "--attn-implementation", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa",
    )
    parser.add_argument(
        "--checkpoint-every", type=int,
        help="Save after processing at least this many rows since the last checkpoint, including overlength rows",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from the latest checkpoint for --output-dir",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the NPZ files and manifest")
    args = parser.parse_args()
    if args.max_documents is not None and args.max_documents <= 0:
        parser.error("--max-documents must be positive")
    if args.checkpoint_every is not None and args.checkpoint_every <= 0:
        parser.error("--checkpoint-every must be positive")
    is_loopres = args.dataset == LOOPRES_ID
    if args.max_seq_length is None:
        args.max_seq_length = 32768 if is_loopres else 2048
    if min(args.max_seq_length, args.batch_tokens) <= 0:
        parser.error("--max-seq-length and --batch-tokens must be positive")
    if not is_loopres and args.max_seq_length > args.batch_tokens:
        parser.error("--batch-tokens must be at least --max-seq-length for Wikipedia or local files")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    if args.dataset == "wikipedia":
        if args.max_documents is None:
            args.max_documents = 340_000
    elif is_loopres:
        if args.text_field != "text":
            parser.error("LoopRes math uses question and generation instead of --text-field")
    elif not Path(args.dataset).is_file():
        parser.error(f"Dataset file does not exist: {args.dataset}")
    return args


def loopres_math_documents(rows):
    for index, row in enumerate(rows):
        domain = row.get("domain")
        if not isinstance(domain, str) or domain.casefold() != "math":
            continue
        question, generation = row.get("question"), row.get("generation")
        if not isinstance(question, str) or not isinstance(generation, str):
            raise ValueError(f"Expected string question and generation in LoopRes source row {index}")
        yield {"text": LOOPRES_TEXT.substitute(question=question, generation=generation)}


def load_dataset_rows(dataset, revision=None):
    from datasets import load_dataset

    if dataset == "wikipedia":
        return load_dataset(WIKIPEDIA_ID, WIKIPEDIA_CONFIG, split="train", streaming=True, revision=revision)
    if dataset == LOOPRES_ID:
        return load_dataset(LOOPRES_ID, LOOPRES_CONFIG, split="train", streaming=True, revision=revision)
    return load_dataset("json", data_files=dataset, split="train", streaming=True)


@contextmanager
def lock_checkpoint(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using checkpoint {path}") from error
        yield


def checkpoint_source(dataset, saved_source):
    if dataset in {"wikipedia", LOOPRES_ID}:
        if saved_source is not None:
            return saved_source
        from huggingface_hub import HfApi

        dataset_id = WIKIPEDIA_ID if dataset == "wikipedia" else LOOPRES_ID
        revision = HfApi().dataset_info(dataset_id).sha
        if not revision:
            raise RuntimeError(f"Could not resolve the revision of {dataset_id}")
        return {"revision": revision}

    path = Path(dataset).resolve()
    stat = path.stat()
    source = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if saved_source is not None and source != saved_source:
        raise ValueError(f"Local dataset changed since the checkpoint: {path}")
    return source


class MomentCheckpoint:
    def __init__(self, path, dataset, identity, interval, saved):
        self.path = path
        self.dataset = dataset
        self.identity = identity
        self.interval = interval
        self.saved = saved
        self.last_position = 0 if saved is None else saved["counts"][0] + saved["counts"][3]
        if saved is not None and not saved["finished"]:
            dataset.load_state_dict(saved["dataset_state"])

    def restore(self, groups, device):
        accumulators = {}
        with np.load(self.path, allow_pickle=False) as archive:
            for _, _, names, _, width in groups:
                name = names[0]
                matrix = archive[name]
                if matrix.shape != (width, width) or matrix.dtype != np.float32:
                    raise ValueError(f"Invalid checkpoint matrix for {name}")
                accumulators[name] = torch.from_numpy(matrix).to(device)
        return accumulators

    def save(self, accumulators, counts, *, finished=False):
        document_count, token_count, _, skipped_overlength = counts
        position = document_count + skipped_overlength
        # Completion can change even when the last periodic save has the same counts.
        if not finished and position - self.last_position < self.interval:
            return
        metadata = {
            "version": 1,
            "identity": self.identity,
            "interval": self.interval,
            "counts": counts,
            "dataset_state": None if finished else self.dataset.state_dict(),
            "finished": finished,
        }
        # Store one CPU matrix at a time. The previous archive survives an interrupted write.
        temporary = self.path.with_suffix(".tmp")
        try:
            with temporary.open("wb") as handle:
                with ZipFile(handle, "w") as archive:
                    with archive.open("metadata.npy", "w") as entry:
                        np.save(entry, np.asarray(json.dumps(metadata)), allow_pickle=False)
                    for name, matrix in accumulators.items():
                        with archive.open(f"{name}.npy", "w", force_zip64=True) as entry:
                            np.save(entry, matrix.cpu().numpy(), allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.last_position = position
        print(f"Checkpoint saved at {document_count:,} documents and {token_count:,} tokens to {self.path}", flush=True)


def token_batches(encoded, max_seq_length, batch_tokens, *, split_long_documents):
    if split_long_documents:
        sequences = [
            tokens[start:start + max_seq_length]
            for tokens in encoded
            for start in range(0, len(tokens), max_seq_length)
        ]
    else:
        sequences = [tokens for tokens in encoded if tokens]

    sequences.sort(key=len, reverse=True)
    batch = []
    width = 0
    for sequence in sequences:
        if batch and (len(batch) + 1) * width > batch_tokens:
            yield batch
            batch = []
        if not batch:
            width = len(sequence)
        batch.append(sequence)
    if batch:
        yield batch


def projection_groups(model):
    groups = []
    for layer in range(model.config.num_hidden_layers):
        for group, projections in INPUT_GROUPS.items():
            names = tuple(f"model.layers.{layer}.{part}" for part in projections)
            modules = [model.get_submodule(name) for name in names]
            input_dim = modules[0].in_features
            if any(module.in_features != input_dim for module in modules):
                raise ValueError(f"Inconsistent input widths in {names}")
            groups.append((layer, group, names, modules[0], input_dim))
    return groups


@torch.inference_mode()
def collect_moments(model, groups, tokenizer, documents, args, device, checkpoint=None):
    saved = checkpoint.saved if checkpoint is not None else None
    if saved is None:
        accumulators = {
            names[0]: torch.zeros((width, width), dtype=torch.float32, device=device)
            for _, _, names, _, width in groups
        }
        document_count = token_count = forward_count = skipped_overlength = 0
    else:
        accumulators = checkpoint.restore(groups, device)
        document_count, token_count, forward_count, skipped_overlength = saved["counts"]
        if saved["finished"]:
            return accumulators, document_count, token_count, forward_count, skipped_overlength
    pending = set()
    valid_indices = None

    def make_hook(name):
        def add_inputs(module, inputs):
            # Each projection must see every mini-batch exactly once.
            pending.remove(name)
            features = inputs[0].reshape(-1, module.in_features)
            if valid_indices is not None:
                features = features.index_select(0, valid_indices)
            features = features.float()
            accumulators[name].addmm_(features.T, features)

        return add_inputs

    source = iter(documents)
    split_long_documents = args.dataset != LOOPRES_ID
    handles = []
    try:
        for _, _, names, module, _ in groups:
            handles.append(module.register_forward_pre_hook(make_hook(names[0])))

        with tqdm(total=args.max_documents, initial=document_count, unit="doc", desc="Collecting input moments") as progress:
            while args.max_documents is None or document_count < args.max_documents:
                window_size = DOCUMENT_WINDOW_SIZE
                if args.max_documents is not None:
                    window_size = min(window_size, args.max_documents - document_count)
                rows = list(islice(source, window_size))
                if not rows:
                    break
                texts = []
                for index, row in enumerate(rows, start=document_count + skipped_overlength):
                    text = row.get(args.text_field)
                    if not isinstance(text, str):
                        raise ValueError(f"Expected a string in field {args.text_field!r} at row {index}")
                    texts.append(text)

                encoded = tokenizer(texts, truncation=False, return_attention_mask=False, verbose=False)["input_ids"]
                if not split_long_documents:
                    encoded = [tokens for tokens in encoded if len(tokens) <= args.max_seq_length]
                    skipped_overlength += len(rows) - len(encoded)
                document_count += len(encoded)

                for batch in token_batches(
                    encoded, args.max_seq_length, args.batch_tokens,
                    split_long_documents=split_long_documents,
                ):
                    input_ids = pad_sequence(
                        [torch.tensor(sequence, dtype=torch.long) for sequence in batch],
                        batch_first=True, padding_value=tokenizer.pad_token_id,
                    )
                    valid_count = sum(map(len, batch))
                    attention_mask = None
                    valid_indices = None
                    if valid_count != input_ids.numel():
                        lengths = torch.tensor([len(sequence) for sequence in batch])
                        mask = torch.arange(input_ids.size(1)) < lengths[:, None]
                        attention_mask = mask.to(device)
                        # Compute indices once on CPU and reuse them in every hook.
                        valid_indices = mask.flatten().nonzero(as_tuple=True)[0].to(device)
                    pending.update(accumulators)
                    model.model(input_ids=input_ids.to(device), attention_mask=attention_mask, use_cache=False)
                    if pending:
                        raise RuntimeError(f"Forward skipped the following projections: {sorted(pending)}")
                    token_count += valid_count
                    forward_count += 1

                progress.set_postfix(tokens=token_count, forwards=forward_count, skipped_overlength=skipped_overlength, refresh=False)
                progress.update(len(encoded))
                if checkpoint is not None and document_count != args.max_documents:
                    checkpoint.save(accumulators, (document_count, token_count, forward_count, skipped_overlength))
    finally:
        for handle in handles:
            handle.remove()

    if token_count == 0 and skipped_overlength == 0:
        raise ValueError("No tokens were collected from the dataset")
    counts = (document_count, token_count, forward_count, skipped_overlength)
    if checkpoint is not None and token_count:
        checkpoint.save(accumulators, counts, finished=True)
    return (accumulators, *counts)


def save_moments(
    groups, accumulators, document_count, token_count, forward_count, skipped_overlength, args, *, identity=None,
):
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    is_loopres = args.dataset == LOOPRES_ID
    dataset_configs = {"wikipedia": WIKIPEDIA_CONFIG, LOOPRES_ID: LOOPRES_CONFIG}
    manifest = {
        "format_version": 2,
        "collection_mode": "one_forward_per_batch",
        "model": MODEL_ID,
        "model_alias": MODEL_ID,
        "dataset": args.dataset,
        "dataset_config": dataset_configs.get(args.dataset),
        "text_field": args.text_field,
        "sample_size": document_count,
        "token_count": token_count,
        "forward_count": forward_count,
        "max_sequence_length": args.max_seq_length,
        "batch_tokens": args.batch_tokens,
        "long_document_policy": "skip_overlength" if is_loopres else "independent_chunks",
        "model_dtype": args.model_dtype,
        "attention_implementation": args.attn_implementation,
        "precision": "float32",
        "probability_weighted": False,
        "module_to_covariance": {},
    }
    if is_loopres:
        manifest.update(
            dataset_split="train", domain_filter="math", text_template=LOOPRES_TEXT.template,
            skipped_overlength=skipped_overlength,
        )
    if identity is not None:
        manifest.update(model_revision=identity["model_revision"], dataset_revision=identity["source"].get("revision"))
    # Publish a complete directory so readers never see a partial set of matrices.
    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as staging:
        directory = Path(staging) / "results"
        directory.mkdir()
        for layer, group, names, _, width in groups:
            matrix = accumulators.pop(names[0]).cpu().numpy()
            if not np.isfinite(matrix).all():
                raise ValueError(f"Nonfinite second moment sum for {names[0]}")
            filename = f"layer-{layer:02d}-{group}.npz"
            np.savez(
                directory / filename,
                **{"mom2.mom2": matrix, "mom2.count": np.int64(token_count), "sample_size": np.int64(document_count)},
            )
            for name in names:
                manifest["module_to_covariance"][name] = {
                    "layer": layer,
                    "target": name.rsplit(".", 1)[1],
                    "covariance_group": group,
                    "representative_module": names[0],
                    "cache_file": str(output_dir / filename),
                    "input_dim": width,
                }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(output_dir)
        directory.rename(output_dir)


def run(args, checkpoint_path=None):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    saved = None
    model_revision = None
    source = {}
    if checkpoint_path is not None:
        settings = {
            "model": MODEL_ID,
            "dataset": args.dataset,
            "text_field": args.text_field,
            "max_documents": args.max_documents,
            "max_seq_length": args.max_seq_length,
            "batch_tokens": args.batch_tokens,
            "model_dtype": args.model_dtype,
            "attn_implementation": args.attn_implementation,
            "datasets_version": version("datasets"),
            "document_window_size": DOCUMENT_WINDOW_SIZE,
            "text_template": LOOPRES_TEXT.template if args.dataset == LOOPRES_ID else None,
        }
        if args.resume:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"No completed checkpoint at {checkpoint_path}")
            with np.load(checkpoint_path, allow_pickle=False) as archive:
                saved = json.loads(archive["metadata"].item())
            if saved["version"] != 1 or saved["identity"]["settings"] != settings:
                raise ValueError("Checkpoint settings differ. Resume with the original data and collection settings.")
            model_revision = saved["identity"]["model_revision"]
        elif checkpoint_path.exists():
            raise FileExistsError(f"Checkpoint exists at {checkpoint_path}. Use --resume to continue it.")
        source = checkpoint_source(args.dataset, None if saved is None else saved["identity"]["source"])

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu --model-dtype float32 for a small CPU run.")
    config = AutoConfig.from_pretrained(MODEL_ID, revision=model_revision)
    if args.max_seq_length > config.max_position_embeddings:
        raise ValueError(f"--max-seq-length exceeds model limit {config.max_position_embeddings}")
    if checkpoint_path is not None and model_revision is None:
        model_revision = getattr(config, "_commit_hash", None)
        if not model_revision:
            raise RuntimeError("Could not resolve the model revision for checkpointing")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=config, dtype=getattr(torch, args.model_dtype),
        attn_implementation=args.attn_implementation, revision=model_revision,
    ).to(device).eval()
    groups = projection_groups(model)
    accumulator_gib = sum(width**2 * 4 for _, _, _, _, width in groups) / 1024**3
    print(f"Collecting {len(groups)} FP32 matrices on {device} ({accumulator_gib:.2f} GiB)", flush=True)
    dataset = load_dataset_rows(args.dataset, revision=source.get("revision"))
    checkpoint = None
    identity = None
    if checkpoint_path is not None:
        identity = {"settings": settings, "model_revision": model_revision, "source": source}
        interval = args.checkpoint_every if args.checkpoint_every is not None else saved["interval"]
        checkpoint = MomentCheckpoint(checkpoint_path, dataset, identity, interval, saved)
        if saved is not None:
            print(f"Resuming from {checkpoint_path} at {saved['counts'][0]:,} documents", flush=True)
    documents = loopres_math_documents(dataset) if args.dataset == LOOPRES_ID else dataset
    accumulators, document_count, token_count, forward_count, skipped_overlength = collect_moments(
        model, groups, tokenizer, documents, args, device, checkpoint=checkpoint,
    )
    if skipped_overlength:
        print(f"Skipped {skipped_overlength:,} samples with more than {args.max_seq_length:,} tokens.")
    if token_count == 0:
        print("No eligible samples remained for second moment estimation.")
    else:
        save_moments(groups, accumulators, document_count, token_count, forward_count, skipped_overlength, args, identity=identity)
        print(f"Saved {len(groups)} matrices from {document_count:,} documents and {token_count:,} tokens to {args.output_dir}")
    if checkpoint is not None:
        checkpoint.path.unlink(missing_ok=True)


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    checkpoint_path = output_dir.with_name(f".{output_dir.name}.checkpoint.npz")
    if args.resume or args.checkpoint_every is not None:
        with lock_checkpoint(checkpoint_path):
            checkpoint_path.with_suffix(".tmp").unlink(missing_ok=True)
            run(args, checkpoint_path)
    else:
        if checkpoint_path.exists():
            raise FileExistsError(f"Checkpoint exists at {checkpoint_path}. Use --resume to continue it.")
        run(args)


if __name__ == "__main__":
    main()
