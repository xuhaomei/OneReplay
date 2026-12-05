import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_jsonl(rows, output):
    if output.exists():
        raise FileExistsError(f"输出文件已存在，请更换路径：{output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    )
    count = 0
    try:
        with temporary:
            for count, row in enumerate(rows, start=1):
                temporary.write(json.dumps(row, ensure_ascii=False) + "\n")
        # 导出成功后再发布文件，同时避免覆盖并行任务已经写好的文件。
        output.hardlink_to(temporary.name)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return count


def export_subset(config, output):
    from sft_data import load_sft_tokenizer, selected_examples

    if output.exists():
        raise FileExistsError(f"输出文件已存在，请更换路径：{output}")

    data = config["dataset"].copy()
    data.pop("local_path", None)
    data.pop("streaming", None)
    data.pop("validation_ratio", None)
    tokenizer, _ = load_sft_tokenizer(config)
    with closing(selected_examples(tokenizer, **data)) as samples:
        count = write_jsonl((row for row, _ in samples), output)
    print(f"已保存 {count} 条样本到 {output}")


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(
        description="将所选 Hugging Face SFT 子集保存到本地 JSONL"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument(
        "--output",
        type=Path,
        help="覆盖 dataset.local_path，未指定路径时保存到 data/<source>-<subset>-<split>.jsonl",
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    data = config["dataset"]
    output = Path(
        args.output
        or data.get("local_path")
        or Path("data") / f"{data['source']}-{data['subset']}-{data['split']}.jsonl"
    )
    export_subset(config, output)
