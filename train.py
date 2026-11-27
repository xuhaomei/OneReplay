import argparse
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
    args = TrainingArguments(**config["training"])
    set_seed(args.seed)

    resume_from = config.get("resume_from_checkpoint")
    model_path = resume_from or config["model_name_or_path"]
    tokenizer, turn_end_id = load_sft_tokenizer(config)
    model = AutoModelForCausalLM.from_pretrained(model_path)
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

    trainer = Trainer(
        model=model,
        args=args,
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
    cli_args = parser.parse_args()
    with cli_args.config.open(encoding="utf-8") as config_file:
        train(yaml.safe_load(config_file))
