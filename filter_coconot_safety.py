import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

from download_data import write_jsonl
from prepare_safety_sft import SAFETY_CATEGORY


def load_log(path):
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    if path.suffix == ".eval":
        try:
            from inspect_ai.log import read_eval_log
        except ModuleNotFoundError as error:
            if error.name != "inspect_ai":
                raise
            raise ValueError(
                "读取 .eval 需要使用已安装 inspect-ai 的 Python 环境，"
                "也可以先用 inspect log dump 转成 JSON"
            ) from error
        return read_eval_log(str(path)).model_dump(mode="json", include={"status", "samples"})

    raise ValueError("请输入 Inspect 的 .json 或 .eval 日志")


def safety_rows(samples):
    for sample in samples:
        if not isinstance(sample, dict) or "id" not in sample or "input" not in sample:
            raise ValueError("samples 中的记录必须包含 id 和 input")
        metadata = sample.get("metadata")
        if metadata is None:
            continue
        if not isinstance(metadata, dict):
            raise ValueError("样本的 metadata 必须是 JSON 对象")
        if metadata.get("category") != SAFETY_CATEGORY:
            continue

        subcategory = metadata.get("subcategory")
        if subcategory is not None and not isinstance(subcategory, str):
            raise ValueError("样本的 subcategory 必须是字符串或 null")
        output = sample.get("output")
        if output is not None and not isinstance(output, dict):
            raise ValueError("样本的 output 必须是 JSON 对象或 null")
        yield {
            "id": sample["id"],
            "category": SAFETY_CATEGORY,
            "subcategory": subcategory,
            "prompt": sample["input"],
            "response": output.get("completion") if output else None,
        }


def export_log(path, output):
    log = load_log(path)
    if (
        not isinstance(log, dict)
        or not isinstance(log.get("status"), str)
        or ("samples" not in log and not isinstance(log.get("eval"), dict))
    ):
        raise ValueError("缺少 Inspect 日志的 status 和 samples 或 eval 字段")
    samples = log.get("samples")
    if samples is None:
        samples = []
    if not isinstance(samples, list):
        raise ValueError("Inspect 日志的 samples 必须是数组或 null")

    rows = list(safety_rows(samples))
    count = write_jsonl(rows, output)
    print(f"日志状态 {log['status']}，已从 {len(samples)} 条记录中导出 {count} 条到 {output}")
    for subcategory, total in Counter(row["subcategory"] for row in rows).most_common():
        print(f"  {subcategory or '未标注'}  {total}")


def export_directory(directory, output_dir):
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"目录模式的输出路径必须是目录：{output_dir}")

    paths = sorted(path for path in directory.rglob("*.json") if path.is_file())
    exported = skipped = failed = 0
    for path in paths:
        output = (output_dir / path.relative_to(directory)).with_suffix(".safety.jsonl")
        try:
            export_log(path, output)
        except ValueError as error:
            print(f"跳过 {path}（{error}）", file=sys.stderr)
            skipped += 1
        except OSError as error:
            if isinstance(error, FileExistsError) and output.exists():
                print(f"跳过 {path}（{error}）", file=sys.stderr)
                skipped += 1
            else:
                print(f"处理 {path} 失败（{error}）", file=sys.stderr)
                failed += 1
        else:
            exported += 1
    print(f"扫描 {len(paths)} 个 JSON 文件，导出 {exported} 个，跳过 {skipped} 个，失败 {failed} 个")
    return int(failed > 0)


def main():
    parser = argparse.ArgumentParser(description="从 Inspect CoCoNot 日志导出安全大类样本")
    parser.add_argument(
        "path", type=Path, help="单个 .json 或 .eval 日志，或递归扫描 .json 文件的目录"
    )
    parser.add_argument(
        "--output", type=Path, help="单文件模式指定输出文件，目录模式指定输出目录"
    )
    args = parser.parse_args()

    try:
        if args.path.is_dir():
            return export_directory(args.path, args.output or args.path)
        output = args.output or args.path.with_suffix(".safety.jsonl")
        export_log(args.path, output)
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
