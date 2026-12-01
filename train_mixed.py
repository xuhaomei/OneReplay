from random import Random

from datasets import concatenate_datasets

from train import load_training_config, train, training_parser, training_samples


def mixed_training_samples(tokenizer, data, args):
    data = data.copy()
    math_percent = data.pop("math_percent")
    subset = data.pop("subset", None)
    local_path = data.pop("local_path", None)
    code_path = data.pop("code_path", local_path if subset == "code" else None)
    math_path = data.pop("math_path", local_path if subset == "math" else None)

    code = training_samples(tokenizer, {**data, "subset": "code", "local_path": code_path})
    mixed = code
    math_count = 0
    if math_percent:
        math = training_samples(
            tokenizer, {**data, "subset": "math", "local_path": math_path}
        )
        math_total = len(math)
        math_count = math_total * math_percent // 100
        if 0 < math_count < math_total:
            seed = args.data_seed if args.data_seed is not None else args.seed
            indices = Random(seed).sample(range(math_total), math_count)
            math = math.select(indices)
        if math_count:
            mixed = concatenate_datasets([code, math])

    if args.should_log:
        print(
            f"混合数据（划分验证集前）：code {len(code)} 条，math {math_count} 条",
            flush=True,
        )
    return mixed


if __name__ == "__main__":
    parser = training_parser("使用 code + n% math 混合数据进行 SFT")
    parser.add_argument(
        "--math-percent",
        type=int,
        required=True,
        metavar="N",
        help="从可训练 math 样本中抽取的百分比，取 0 到 100 的整数",
    )
    args = parser.parse_args()
    if not 0 <= args.math_percent <= 100:
        parser.error("--math-percent 必须在 0 到 100 之间")
    config = load_training_config(parser, args)
    if config["dataset"].get("streaming", False) is not False:
        parser.error("混合训练需要 dataset.streaming=false，以便统计可训练的 math 样本")
    config["dataset"]["math_percent"] = args.math_percent
    train(config, prepare_dataset=mixed_training_samples)
