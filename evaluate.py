import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from evalplus.data.humaneval import _ready_human_eval_plus_path
from evalplus.data.mbpp import _ready_mbpp_plus_path
from evalplus.data.utils import stream_jsonl
from evalplus.sanitize import sanitize
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from eval_math import final_answer, score_math
from sft_data import configure_chat


MATH_TASKS = {
    "aime25": ("math-ai/aime25", None, "test"),
    "aime26": ("MathArena/aime_2026", None, "train"),
    "amc23": ("math-ai/amc23", None, "test"),
    "olympiadbench": ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train"),
    "math500": ("HuggingFaceH4/MATH-500", None, "test"),
}
CODE_TASKS = {
    "humaneval_plus": _ready_human_eval_plus_path,
    "mbpp_plus": _ready_mbpp_plus_path,
}


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def math_prompt(row):
    question = row.get("problem", row.get("question"))
    instruction = r"Put your final answer in \boxed{...}."
    if row.get("is_multiple_answer"):
        instruction = r"Put all final answers in one \boxed{...}, separated by commas."
    if row.get("unit"):
        instruction += " Keep the unit outside the box."
    return f"{question}\n\n{instruction}"


def code_prompt(row):
    return (
        "Complete the Python function below. Keep its signature and return the full "
        f"implementation in one Python code block.\n\n{row['prompt']}"
    )


@torch.inference_mode()
def generate(
    model, tokenizer, stop_ids, rows, prompt, batch_size, max_new_tokens,
    *, enable_thinking=False,
):
    generation = GenerationConfig(
        do_sample=False,
        use_cache=True,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_ids or None,
    )
    for start in tqdm(range(0, len(rows), batch_size), desc="生成", unit="batch"):
        batch = [
            rows[index] for index in range(start, min(start + batch_size, len(rows)))
        ]
        chats = [[{"role": "user", "content": prompt(row)}] for row in batch]
        inputs = tokenizer.apply_chat_template(
            chats,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            padding=True,
            return_dict=True,
            return_tensors="pt",
            tokenizer_kwargs={
                "return_token_type_ids": False,
                "return_attention_mask": True,
            },
        ).to(model.device)
        output = model.generate(
            **inputs, generation_config=generation, use_model_defaults=False
        )
        # 只保留新生成的 token，左侧 padding 和题面不参与判分。
        completions = output[:, inputs["input_ids"].shape[1] :].tolist()
        for row, tokens in zip(batch, completions):
            end = next(
                (index for index, token in enumerate(tokens) if token in stop_ids), None
            )
            generated_tokens = end + 1 if end is not None else len(tokens)
            yield row, {
                "response": tokenizer.decode(
                    tokens[:generated_tokens], skip_special_tokens=True
                ),
                "generated_tokens": generated_tokens,
                "hit_length_limit": end is None and generated_tokens == max_new_tokens,
            }


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def evaluate_math(task, generate_rows, args):
    repo, subset, split = MATH_TASKS[task]
    rows = load_dataset(repo, subset, split=split)
    if task == "olympiadbench":
        rows = rows.select_columns(
            ["id", "question", "final_answer", "is_multiple_answer", "unit", "error"]
        )
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))

    correct = missing = truncated = 0
    with (args.output_dir / f"{task}.jsonl").open("w", encoding="utf-8") as stream:
        for index, (row, generation) in enumerate(
            generate_rows(rows, math_prompt, args.math_max_new_tokens)
        ):
            answer = final_answer(generation["response"])
            passed = score_math(task, row, answer)
            correct += passed
            missing += answer is None
            truncated += generation["hit_length_limit"]
            result = {
                "id": row.get(
                    "id", row.get("problem_idx", row.get("unique_id", index))
                ),
                "question": row.get("problem", row.get("question")),
                "gold": row.get("answer", row.get("final_answer")),
                "answer": answer,
                "correct": passed,
                **generation,
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    return {
        "dataset": repo,
        "subset": subset,
        "split": split,
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "missing_answer": missing,
        "hit_length_limit": truncated,
    }


def generate_code(task, generate_rows, args):
    archive = CODE_TASKS[task]()
    rows = list(stream_jsonl(str(archive)))[: args.limit]

    samples = args.output_dir / f"{task}.jsonl"
    truncated = 0
    with samples.open("w", encoding="utf-8") as stream:
        for row, generation in generate_rows(
            rows, code_prompt, args.code_max_new_tokens
        ):
            solution = sanitize(generation["response"], entrypoint=row["entry_point"])
            truncated += generation["hit_length_limit"]
            result = {"task_id": row["task_id"], "solution": solution, **generation}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    return {
        "total": len(rows),
        "hit_length_limit": truncated,
        "status": "generated",
    }


def main():
    parser = argparse.ArgumentParser(
        description="测评 Hugging Face 模型或本地 checkpoint"
    )
    tasks = [*MATH_TASKS, *CODE_TASKS]
    parser.add_argument("--model", required=True, help="模型 ID 或本地 checkpoint 路径")
    parser.add_argument(
        "--tokenizer", help="指定 tokenizer，便于基础模型和微调模型共享对话模板"
    )
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="本次评估的新输出目录"
    )
    parser.add_argument("--batch-size", type=positive_integer, default=8)
    parser.add_argument("--math-max-new-tokens", type=positive_integer, default=4096)
    parser.add_argument("--code-max-new-tokens", type=positive_integer, default=2048)
    parser.add_argument(
        "--thinking",
        dest="enable_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="切换支持该开关的模型的 thinking 模式，省略时沿用旧评估行为",
    )
    parser.add_argument(
        "--limit", type=positive_integer, help="每项最多评估多少题，用于试跑"
    )
    # 旧命令中的 --generate-only 仍可使用。
    parser.add_argument(
        "--generate-only", action="store_true", default=True, help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.tokenizer = args.tokenizer or args.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    turn_end = configure_chat(tokenizer, thinking_switch=args.enable_thinking is not None)
    tokenizer.padding_side = "left"
    stop_ids = list(
        dict.fromkeys(
            token_id
            for token_id in (tokenizer.eos_token_id, turn_end)
            if token_id is not None
        )
    )
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    )

    def generate_rows(rows, prompt, max_new_tokens):
        return generate(
            model, tokenizer, stop_ids, rows, prompt, args.batch_size, max_new_tokens,
            enable_thinking=args.enable_thinking is True,
        )

    summary = {
        "config": {
            **vars(args),
            "output_dir": str(args.output_dir),
            "dtype": str(dtype),
            "decoding": "greedy",
        },
        "results": {},
    }
    for task in dict.fromkeys(args.tasks):
        print(f"评估 {task}", flush=True)
        run_task = evaluate_math if task in MATH_TASKS else generate_code
        metrics = run_task(task, generate_rows, args)
        summary["results"][task] = metrics
        write_json(args.output_dir / "summary.json", summary)
        print(json.dumps({task: metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
