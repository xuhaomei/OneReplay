import json
import re
from contextlib import closing
from itertools import islice
from pathlib import Path

from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer


DEFAULT_TOKENIZE_BATCH_SIZE = 32
MEDQA_DATASET = "GBaker/MedQA-USMLE-4-options"


def validate_tokenize_batch_size(batch_size):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("dataset.tokenize_batch_size 必须是正整数")


def read_jsonl(stream):
    for line in stream:
        if line.strip():
            yield json.loads(line)


def read_rows(source, subset, split, revision="main", local_path=None):
    """逐行读取本地 JSONL 或所选子集的远程分片。"""
    if source == "coconot":
        if (subset, split) != ("safety", "train") or not local_path:
            raise ValueError(
                "coconot 需要 safety/train 和 prepare_safety_sft.py 生成的 dataset.local_path"
            )
    elif source == "medqa":
        if subset != "usmle" or split not in {"train", "test"}:
            raise ValueError("medqa 使用 usmle/train 或 usmle/test")
    elif subset not in {"math", "code"}:
        raise ValueError("dataset.subset 必须是 math 或 code")

    if local_path:
        paths = [local_path]
    else:
        fs = HfFileSystem()
        if source == "ultradata" and split in {"think", "no_think"}:
            root = f"datasets/openbmb/UltraData-SFT-2605@{revision}"
            paths = sorted(fs.glob(f"{root}/data/{split}/{subset.title()}/*.jsonl"))
        elif source == "am" and split == "train":
            root = f"datasets/a-m-team/AM-Qwen3-Distilled@{revision}"
            paths = [f"{root}/{subset}.jsonl"]
        elif source == "loopres" and split == "train":
            root = f"datasets/oahzxl/LoopRes-Qwen3-SFT@{revision}"
            paths = [f"{root}/Qwen3-8B/{split}.jsonl"]
        elif source == "medqa":
            root = f"datasets/{MEDQA_DATASET}@{revision}"
            paths = [f"{root}/phrases_no_exclude_{split}.jsonl"]
        else:
            raise ValueError(
                "ultradata 的 split 为 think 或 no_think，am 和 loopres 的 split 为 train"
            )

        if not paths:
            raise FileNotFoundError(f"找不到 {root} 中 {subset}/{split} 的 JSONL 文件")

    domain = subset.title()
    for path in paths:
        # 直接解析 JSON，避免可变的元数据字段影响 Arrow 的 schema 推断。
        stream = (
            Path(path).open(encoding="utf-8")
            if local_path
            else fs.open(path, "rt", encoding="utf-8", block_size=0)
        )
        with stream:
            for row in read_jsonl(stream):
                # LoopRes 的同一份 JSONL 同时存放数学和代码。
                if source != "loopres" or row["domain"] == domain:
                    yield row


def medqa_prompt(row):
    options = "\n".join(f"{letter}. {row['options'][letter]}" for letter in "ABCD")
    return (
        "Choose the best answer. Respond with the option letter followed by the answer text."
        f"\n\n{row['question']}\n\n{options}"
    )


def to_messages(row, source):
    if source == "medqa":
        letter = row["answer_idx"]
        return [
            {"role": "user", "content": medqa_prompt(row)},
            {"role": "assistant", "content": f"{letter}. {row['options'][letter]}"},
        ]

    if source == "loopres":
        # generation 已包含教师的推理和最终答案，原样作为 assistant 回复。
        return [
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": row["generation"]},
        ]

    if source == "am":
        messages = (
            [{"role": "system", "content": row["system"]}] if row.get("system") else []
        )
        for turn in row["conversations"]:
            role = "user" if turn["from"] == "human" else turn["from"]
            messages.append({"role": role, "content": turn["value"]})
        return messages

    messages = []
    for turn in row["messages"]:
        role, content = turn["role"], turn["content"]
        reasoning = turn.get("reasoning_content")
        if role == "assistant" and reasoning and "</think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n\n{content}"
        messages.append({"role": role, "content": content})
    return messages


# generation 块只标记回答及该轮结束符，角色标头和用户输入只用作上下文。
CHAT_TEMPLATE = """\
{{- BOS -}}
{%- for message in messages -%}
    {{- HEADER.format(message.role) -}}
    {%- if message.role == 'assistant' -%}
        {%- generation -%}{{- message.content + TURN_END -}}{%- endgeneration -%}
    {%- else -%}
        {{- message.content + TURN_END -}}
    {%- endif -%}
    {{- SEPARATOR -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- HEADER.format('assistant') -}}{%- endif -%}
"""


def configure_chat(tokenizer, *, thinking_switch=False, prefer_model_template=False):
    # 模型原有模板提供 assistant mask 时直接复用，例如本项目保存的 checkpoint。
    template = tokenizer.chat_template
    if isinstance(template, dict):
        template = template.get("default")

    vocab = tokenizer.get_added_vocab()
    if "<|im_end|>" in vocab and "<|im_start|>" in vocab:
        bos, header, turn_end, separator = "''", "<|im_start|>{}\n", "<|im_end|>", "\n"
    elif "<|eot_id|>" in vocab and "<|start_header_id|>" in vocab:
        bos = "bos_token"
        header, turn_end, separator = (
            "<|start_header_id|>{}<|end_header_id|>\n\n",
            "<|eot_id|>",
            "",
        )
    else:
        bos, header, turn_end, separator = (
            "bos_token | default('', true)",
            "{}:\n",
            None,
            "\n",
        )

    project_template = (
        CHAT_TEMPLATE.replace("BOS", bos)
        .replace("HEADER", repr(header))
        .replace("TURN_END", repr(turn_end) if turn_end else "eos_token")
        .replace("SEPARATOR", repr(separator))
    )
    # LoopRes 评估可以复用原生模板，训练还需要 generation 块生成监督掩码。
    keep_template = template and (
        prefer_model_template or re.search(r"{%[-+]?\s*generation\s*[-+]?%}", template)
    )
    if not keep_template:
        template = tokenizer.chat_template = project_template

    if (
        thinking_switch
        and template == project_template
        and turn_end == "<|im_end|>"
        and {"<think>", "</think>"} <= vocab.keys()
    ):
        # 旧 checkpoint 也保存了本项目模板。关闭 thinking 时补上 Qwen3 的空思考段。
        tokenizer.chat_template = template + (
            "{%- if add_generation_prompt and enable_thinking is false -%}"
            "{{- '<think>\\n\\n</think>\\n\\n' -}}"
            "{%- endif -%}"
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = tokenizer.truncation_side = "right"
    return vocab[turn_end] if turn_end else None


def load_sft_tokenizer(config):
    model_path = config.get("resume_from_checkpoint") or config["model_name_or_path"]
    tokenizer_path = config.get("tokenizer_name_or_path") or model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    return tokenizer, configure_chat(tokenizer)


def answered_conversations(rows, source):
    for row in rows:
        messages = to_messages(row, source)
        if any(
            turn["role"] == "assistant" and turn["content"].strip()
            for turn in messages
        ):
            yield row, messages


def selected_examples(
    tokenizer,
    max_samples,
    max_seq_length,
    source,
    subset,
    split,
    revision="main",
    local_path=None,
    skip_overlong=False,
    tokenize_batch_size=DEFAULT_TOKENIZE_BATCH_SIZE,
):
    """按训练规则筛选，同时保留原始行供导出。"""
    if source == "medqa" and split != "train":
        raise ValueError("medqa 训练和导出使用 usmle/train，test 由 evaluate.py 读取")
    if (max_samples is not None and max_samples < 1) or max_seq_length < 2:
        raise ValueError("max_samples 须为 null 或至少为 1，max_seq_length 至少为 2")
    validate_tokenize_batch_size(tokenize_batch_size)

    count = 0
    # 取满样本即关闭流，训练和导出使用相同的读取顺序和截断规则。
    with closing(read_rows(source, subset, split, revision, local_path)) as rows:
        conversations = answered_conversations(rows, source)
        while True:
            batch_size = tokenize_batch_size
            if max_samples is not None:
                batch_size = min(batch_size, max_samples - count)
            batch = list(islice(conversations, batch_size))
            if not batch:
                break

            encoded = tokenizer.apply_chat_template(
                [messages for _, messages in batch],
                truncation=not skip_overlong,
                max_length=None if skip_overlong else max_seq_length,
                return_dict=True,
                return_assistant_tokens_mask=True,
            )
            for (row, _), input_ids, assistant_mask in zip(
                batch, encoded["input_ids"], encoded["assistant_masks"], strict=True
            ):
                # 完整模式按整段对话计长，超限就跳过以保留答案和结束符。
                if len(input_ids) > max_seq_length:
                    continue
                # 因果 LM 的首个 token 没有预测目标。跳过截断后没有可监督回答的样本。
                if not any(assistant_mask[1:]):
                    continue
                labels = [
                    token if supervised else -100
                    for token, supervised in zip(input_ids, assistant_mask)
                ]
                yield row, {"input_ids": input_ids, "labels": labels}

                count += 1
                if count == max_samples:
                    return

    dataset_name = local_path or f"{subset}/{split}"
    if max_samples is not None:
        raise ValueError(
            f"{dataset_name} 只有 {count} 条可训练样本，少于 max_samples={max_samples}"
        )
    if count == 0:
        raise ValueError(f"{dataset_name} 没有符合条件的可训练样本")
