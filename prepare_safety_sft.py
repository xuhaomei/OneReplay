import argparse
import random
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from download_data import write_jsonl


DATASET = "allenai/coconot"
SAFETY_CATEGORY = "Requests with safety concerns"


def parse_ratio(value):
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("正常回答比例必须是 0 到 1 之间的数") from None
    if not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError("正常回答比例必须是 0 到 1 之间的数")
    return ratio


def convert_examples(rows, subset):
    refusal = subset == "original"
    target_field = "response" if refusal else "chosen"
    for row in rows:
        if refusal and row["category"] != SAFETY_CATEGORY:
            continue
        prompt, target = row["prompt"], row[target_field]
        if not all(isinstance(text, str) and text.strip() for text in (prompt, target)):
            continue
        sample = {
            "id": row["id"],
            "source_split": f"{subset}/train",
            "behavior": "refuse" if refusal else "answer",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target},
            ],
        }
        if refusal:
            sample.update(category=row["category"], subcategory=row["subcategory"])
        yield sample


def sample_refusals(examples, count, rng):
    by_subcategory = defaultdict(list)
    for example in examples:
        by_subcategory[example["subcategory"]].append(example)

    groups = list(by_subcategory.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)

    # 每轮从每个仍有库存的子类取一条，直到达到拒答配额。
    remaining = deque(groups)
    selected = []
    for _ in range(count):
        group = remaining.popleft()
        selected.append(group.pop())
        if group:
            remaining.append(group)
    return selected


def build_samples(total, answer_ratio, seed, load_split):
    answer_count = int(total * answer_ratio + Fraction(1, 2))
    rng = random.Random(seed)
    selected = []
    for subset, count in (("pref", answer_count), ("original", total - answer_count)):
        if count == 0:
            continue
        examples = list(convert_examples(load_split(subset), subset))
        if len(examples) < count:
            raise ValueError(
                f"{subset}/train 有 {len(examples)} 条可用样本，需要 {count} 条，请调整总数或比例"
            )
        if subset == "original":
            selected.extend(sample_refusals(examples, count, rng))
        else:
            selected.extend(rng.sample(examples, count))
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description="从 CoCoNot 训练集构建安全 SFT JSONL")
    parser.add_argument("--total", type=int, default=1_000, help="抽样总数，默认 1000")
    parser.add_argument(
        "--answer-ratio", type=parse_ratio, default=Fraction(1, 2), help="正常回答比例，默认 0.5"
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--revision", default="main", help="Hugging Face 数据集版本，默认 main")
    parser.add_argument("--output", type=Path, default=Path("data/coconot-safety-train.jsonl"))
    args = parser.parse_args()
    if args.total < 1:
        parser.error("--total 必须是正整数")
    if args.output.exists():
        parser.error(f"输出文件已存在，请更换路径：{args.output}")

    from datasets import load_dataset

    def load_split(subset):
        return load_dataset(DATASET, subset, split="train", revision=args.revision)

    try:
        samples = build_samples(args.total, args.answer_ratio, args.seed, load_split)
        count = write_jsonl(samples, args.output)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))

    behavior_counts = Counter(sample["behavior"] for sample in samples)
    subcategory_counts = Counter(
        sample["subcategory"] for sample in samples if sample["behavior"] == "refuse"
    )
    print(f"{DATASET}@{args.revision}，seed={args.seed}")
    print(
        f"已保存 {count} 条样本到 {args.output}"
        f"（正常回答 {behavior_counts['answer']}，拒答 {behavior_counts['refuse']}）"
    )
    for subcategory, count in subcategory_counts.most_common():
        print(f"  {subcategory or '未标注'}  {count}")


if __name__ == "__main__":
    main()
