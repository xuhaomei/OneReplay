import argparse
import ast
import gzip
import json
import os
import re
from contextlib import closing
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import dedent
from urllib.request import urlopen

import torch
from datasets import load_dataset
from evalplus.data.humaneval import HUMANEVAL_PLUS_VERSION
from evalplus.data.mbpp import MBPP_PLUS_VERSION
from evalplus.data.utils import get_dataset_metadata, stream_jsonl
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from eval_math import score_loopres
from sft_data import MEDQA_DATASET, configure_chat, medqa_prompt, read_rows


MATH_TASKS = {
    "aime25": ("math-ai/aime25", None, "test"),
    "aime26": ("MathArena/aime_2026", None, "train"),
    "amc23": ("math-ai/amc23", None, "test"),
    "olympiadbench": ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train"),
    "math500": ("HuggingFaceH4/MATH-500", None, "test"),
}
CODE_TASKS = {
    "humaneval_plus": ("HumanEvalPlus", HUMANEVAL_PLUS_VERSION, "HUMANEVAL_OVERRIDE_PATH"),
    "mbpp_plus": ("MbppPlus", MBPP_PLUS_VERSION, "MBPP_OVERRIDE_PATH"),
}
CODE_BLOCK = re.compile(
    r"^[ \t]*```([^`\r\n]*)\r?\n(.*?)(?:^[ \t]*```[ \t]*\r?$|\Z)",
    re.MULTILINE | re.DOTALL,
)
# LoopRes 附录 A.5 和官方 configs/eval.yaml 中 Qwen3-1.7B 的设置。
LOOPRES_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
LOOPRES_MAX_NEW_TOKENS = 32768
LOOPRES_SAMPLES = {
    "aime25": 16,
    "aime26": 16,
    "amc23": 16,
    "olympiadbench": 1,
    "math500": 1,
    "humaneval_plus": 4,
    "mbpp_plus": 2,
    "medqa": 1,
}


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def math_prompt(row):
    question = row.get("problem", row.get("question"))
    instruction = r"Please reason step by step, and put your final answer within \boxed{}."
    return f"{question}\n\n{instruction}"


def code_prompt(row):
    if row.get("assertion"):
        return (
            f"Implement {row['entry_point']} in Python. Match the function name and arguments "
            "in the examples and return the full implementation in one Python code block.\n\n"
            f"{row['prompt']}\n\nExamples:\n{row['assertion'].strip()}"
        )
    return (
        "Complete the Python function below. Keep its signature and return the full "
        f"implementation in one Python code block.\n\n{row['prompt']}"
    )


def extract_solution(response, entrypoint):
    # 优先使用最终回答中的实现。缺少最终答案时也检查推理中的代码块。
    for text in reversed(response.rsplit("</think>", 1)):
        blocks = [
            body for language, body in CODE_BLOCK.findall(text)
            if language.strip().lower() in {"", "python", "python3", "py"}
        ]
        for candidate in [*reversed(blocks), text]:
            code = dedent(candidate).strip()
            try:
                module = ast.parse(code)
            except SyntaxError:
                continue
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entrypoint
                for node in module.body
            ):
                return code
    return ""


def encode_prompts(tokenizer, rows, prompt, enable_thinking, *, padding=False):
    chats = [[{"role": "user", "content": prompt(row)}] for row in rows]
    return tokenizer.apply_chat_template(
        chats,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        padding=padding,
        return_dict=True,
        return_tensors="pt" if padding else None,
        tokenizer_kwargs={
            "return_token_type_ids": False,
            "return_attention_mask": padding,
        },
    )


def decode_completion(tokenizer, tokens, stop_ids, max_new_tokens, *, length_capped=False):
    # 停止 token 计入生成长度，之后的 padding 不计入。
    end = next((i for i, token in enumerate(tokens) if token in stop_ids), None)
    generated_tokens = end + 1 if end is not None else len(tokens)
    return {
        "response": tokenizer.decode(tokens[:generated_tokens], skip_special_tokens=True),
        "generated_tokens": generated_tokens,
        "hit_length_limit": end is None and (length_capped or generated_tokens == max_new_tokens),
    }


def response_budget(max_new_tokens, context_length, prompt_length):
    if context_length is None:
        return max_new_tokens
    remaining = context_length - prompt_length
    if remaining < 1:
        raise ValueError(f"题面占用 {prompt_length} tokens，上下文窗口只有 {context_length} tokens")
    return min(max_new_tokens, remaining)


@torch.inference_mode()
def generate(
    model, tokenizer, stop_ids, rows, prompt, max_new_tokens,
    *, batch_size, enable_thinking, sampling, samples,
):
    generation = GenerationConfig(
        do_sample=sampling is not None,
        use_cache=True,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_ids or None,
        **(sampling or {}),
    )
    # 按请求分批，--batch-size 始终限制同时生成的序列数。
    requests = (row for row in rows for _ in range(samples))
    batches = range(0, len(rows) * samples, batch_size)
    for _ in tqdm(batches, desc="生成", unit="batch"):
        batch = list(islice(requests, batch_size))
        inputs = encode_prompts(
            tokenizer, batch, prompt, enable_thinking, padding=True
        ).to(model.device)
        prompt_length = inputs["input_ids"].shape[1]
        if sampling is not None:
            # Transformers 同批共用一个生成上限，按组内最长题面留空间。
            generation.max_new_tokens = response_budget(
                max_new_tokens, getattr(model.config, "max_position_embeddings", None),
                prompt_length,
            )
        output = model.generate(
            **inputs, generation_config=generation, use_model_defaults=False
        )
        # 只保留新生成的 token，左侧 padding 和题面不参与判分。
        completions = output[:, prompt_length:].tolist()
        for row, tokens in zip(batch, completions, strict=True):
            yield row, decode_completion(tokenizer, tokens, stop_ids, generation.max_new_tokens)


def generate_vllm(
    model, tokenizer, stop_ids, rows, prompt, max_new_tokens,
    *, enable_thinking, sampling, samples, seed,
):
    from vllm import SamplingParams

    if len(rows) == 0:
        return
    # 直接传入套用聊天模板后的 token ID，整项任务交给 vLLM 调度。
    inputs = encode_prompts(tokenizer, rows, prompt, enable_thinking)
    prompts = [{"prompt_token_ids": tokens} for tokens in inputs["input_ids"]]
    stop_settings = dict(
        stop_token_ids=stop_ids,
        ignore_eos=True,  # EOS 和对话结束符均由上面的 stop_token_ids 指定。
        detokenize=False,
    )
    if sampling is None:
        params = SamplingParams(temperature=0, max_tokens=max_new_tokens, **stop_settings)
    else:
        context_length = model.llm_engine.model_config.max_model_len
        params = [
            SamplingParams(
                n=samples,
                seed=seed + index * samples,
                max_tokens=response_budget(max_new_tokens, context_length, len(tokens)),
                **sampling,
                **stop_settings,
            )
            for index, tokens in enumerate(inputs["input_ids"])
        ]
    outputs = model.generate(prompts, sampling_params=params)
    for row, output in zip(rows, outputs, strict=True):
        completions = sorted(output.outputs, key=lambda completion: completion.index)
        if len(completions) != samples:
            raise RuntimeError(f"vLLM 返回了 {len(completions)} 个回答，预期 {samples} 个")
        for completion in completions:
            yield row, decode_completion(
                tokenizer, completion.token_ids, stop_ids, max_new_tokens,
                length_capped=completion.finish_reason == "length",
            )


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def evaluate_math(task, generate_rows, args, samples):
    repo, subset, split = MATH_TASKS[task]
    rows = load_dataset(repo, subset, split=split)
    if task == "olympiadbench":
        rows = rows.select_columns(
            ["id", "question", "final_answer", "is_multiple_answer", "unit"]
        )
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))

    use_loopres = args.protocol == "loopres"
    correct = missing = truncated = 0
    with (args.output_dir / f"{task}.jsonl").open("w", encoding="utf-8") as stream:
        for index, (row, generation) in enumerate(
            generate_rows(rows, math_prompt, args.math_max_new_tokens)
        ):
            problem_index, sample_index = divmod(index, samples)
            gold = row.get("answer", row.get("final_answer"))
            answer, passed = score_loopres(gold, generation["response"])
            correct += passed
            missing += answer is None
            truncated += generation["hit_length_limit"]
            result = {
                "id": row.get(
                    "id", row.get("problem_idx", row.get("unique_id", problem_index))
                ),
                "question": row.get("problem", row.get("question")),
                "gold": gold,
                "answer": answer,
                "correct": passed,
                **generation,
            }
            if use_loopres:
                result["sample_index"] = sample_index
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    # 每道题采样次数相同，所有回答的正确率等于逐题平均的 pass@1。
    total_samples = len(rows) * samples
    metrics = {
        "dataset": repo,
        "subset": subset,
        "split": split,
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / total_samples,
        "missing_answer": missing,
        "hit_length_limit": truncated,
    }
    if use_loopres:
        metrics["pass@1"] = metrics["accuracy"]
        metrics.update(samples_per_problem=samples, total_samples=total_samples)
    return metrics


def evaluate_medqa(task, generate_rows, args, samples):
    with closing(read_rows("medqa", "usmle", "test")) as source_rows:
        rows = list(islice(source_rows, args.limit))
    if not rows:
        raise ValueError(f"{MEDQA_DATASET} 的 test split 没有评估题目")

    correct = missing = truncated = 0
    with (args.output_dir / f"{task}.jsonl").open("w", encoding="utf-8") as stream:
        for index, (row, generation) in enumerate(
            generate_rows(rows, medqa_prompt, args.medqa_max_new_tokens)
        ):
            problem_index, sample_index = divmod(index, samples)
            final = generation["response"].rsplit("</think>", 1)[-1].strip()
            match = re.match(
                r"^(?:Answer:\s*)?([A-D])(?:[.):](?=\s|$)|$)", final, re.IGNORECASE
            )
            answer = match[1].upper() if match else None
            gold = row["answer_idx"]
            passed = answer == gold
            correct += passed
            missing += answer is None
            truncated += generation["hit_length_limit"]
            result = {
                "id": problem_index,
                "question": row["question"],
                "options": row["options"],
                "gold": gold,
                "answer": answer,
                "correct": passed,
                **generation,
            }
            if args.protocol == "loopres":
                result["sample_index"] = sample_index
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    total_samples = len(rows) * samples
    metrics = {
        "dataset": MEDQA_DATASET,
        "split": "test",
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / total_samples,
        "missing_answer": missing,
        "hit_length_limit": truncated,
    }
    if args.protocol == "loopres":
        metrics["pass@1"] = metrics["accuracy"]
        metrics.update(samples_per_problem=samples, total_samples=total_samples)
    return metrics


def code_dataset_path(task):
    name, version, override = CODE_TASKS[task]
    local_path = os.environ.get(override)
    if local_path:
        return Path(local_path).expanduser()

    url, cache_path = get_dataset_metadata(name, version, mini=False)
    path = Path(cache_path)
    if path.exists():
        return path

    print(f"下载 {task} 题库 {url}", flush=True)
    try:
        with urlopen(url, timeout=60) as response:
            data = gzip.decompress(response.read())
    except (OSError, EOFError) as exc:
        raise RuntimeError(f"下载 {task} 失败，可用 {override} 指定本地 .jsonl 或 .jsonl.gz") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def generate_code(task, generate_rows, args, samples):
    archive = code_dataset_path(task)
    print(f"读取 {task} 题库 {archive}", flush=True)
    rows = list(islice(stream_jsonl(str(archive)), args.limit))
    if not rows:
        raise ValueError(f"{archive} 中没有评估题目")
    print(
        f"生成 {task}，{len(rows)} 题 × {samples} 次，每次最多 {args.code_max_new_tokens} tokens",
        flush=True,
    )

    missing = truncated = 0
    output = args.output_dir / f"{task}.jsonl"
    with output.open("w", encoding="utf-8", buffering=1) as stream:
        for index, (row, generation) in enumerate(
            generate_rows(rows, code_prompt, args.code_max_new_tokens)
        ):
            if index == 0:
                print(f"提取代码并写入 {output}", flush=True)
            solution = extract_solution(generation["response"], row["entry_point"])
            missing += not solution
            truncated += generation["hit_length_limit"]
            result = {"task_id": row["task_id"], "solution": solution, **generation}
            if args.protocol == "loopres":
                result["sample_index"] = index % samples
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    metrics = {
        "total": len(rows),
        "missing_solution": missing,
        "hit_length_limit": truncated,
        "status": "generated",
    }
    if args.protocol == "loopres":
        metrics.update(samples_per_problem=samples, total_samples=len(rows) * samples)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="测评 Hugging Face 模型或本地 checkpoint"
    )
    tasks = [*MATH_TASKS, *CODE_TASKS]
    parser.add_argument("--model", required=True, help="模型 ID 或本地 checkpoint 路径")
    parser.add_argument(
        "--backend", choices=("transformers", "vllm"), default="transformers",
        help="生成后端，默认使用 Transformers",
    )
    parser.add_argument(
        "--protocol", choices=("greedy", "loopres"), default="greedy",
        help="解码设置，loopres 使用论文的采样参数和每题采样次数",
    )
    parser.add_argument(
        "--tokenizer", help="指定 tokenizer，便于基础模型和微调模型共享对话模板"
    )
    parser.add_argument("--tasks", nargs="+", choices=[*tasks, "medqa"], default=tasks)
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="本次评估的新输出目录"
    )
    parser.add_argument(
        "--batch-size", type=positive_integer, default=8, help="Transformers 的批大小"
    )
    parser.add_argument(
        "--math-max-new-tokens", type=positive_integer, help="贪心默认 4096，loopres 默认 32768"
    )
    parser.add_argument(
        "--code-max-new-tokens", type=positive_integer, help="贪心默认 2048，loopres 默认 32768"
    )
    parser.add_argument(
        "--medqa-max-new-tokens", type=positive_integer, help="贪心默认 128，loopres 默认 32768"
    )
    parser.add_argument(
        "--samples-per-problem", type=positive_integer, help="覆盖 loopres 模式的每题采样次数"
    )
    parser.add_argument("--seed", type=int, default=0, help="采样随机种子，默认 0")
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

    use_loopres = args.protocol == "loopres"
    if args.samples_per_problem is not None and not use_loopres:
        parser.error("--samples-per-problem 需配合 --protocol loopres 使用")
    if args.seed < 0:
        parser.error("--seed 必须为非负整数")
    sampling = LOOPRES_SAMPLING if use_loopres else None
    args.math_max_new_tokens = args.math_max_new_tokens or (LOOPRES_MAX_NEW_TOKENS if use_loopres else 4096)
    args.code_max_new_tokens = args.code_max_new_tokens or (LOOPRES_MAX_NEW_TOKENS if use_loopres else 2048)
    args.medqa_max_new_tokens = args.medqa_max_new_tokens or (
        LOOPRES_MAX_NEW_TOKENS if use_loopres else 128
    )
    if use_loopres and args.enable_thinking is None:
        args.enable_thinking = True

    if args.backend == "vllm":
        try:
            from vllm import LLM
        except ModuleNotFoundError as exc:
            if exc.name != "vllm":
                raise
            parser.error("vLLM 后端需要先安装 requirements-vllm.txt")
        if not torch.cuda.is_available():
            parser.error("vLLM 后端需要在可见 CUDA GPU 的节点上运行")

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.tokenizer = args.tokenizer or args.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    turn_end = configure_chat(
        tokenizer,
        thinking_switch=args.enable_thinking is not None,
        prefer_model_template=use_loopres,
    )
    tokenizer.padding_side = "left"
    stop_tokens = [tokenizer.eos_token_id, turn_end]
    if use_loopres:
        stop_tokens.append(tokenizer.get_added_vocab().get("<|endoftext|>"))
    stop_ids = list(dict.fromkeys(token for token in stop_tokens if token is not None))
    if args.backend == "vllm":
        model = LLM(
            model=args.model,
            tokenizer=args.tokenizer,
            dtype=str(dtype).removeprefix("torch."),
            generation_config="vllm",
        )
        generate_batches = partial(generate_vllm, model, tokenizer, stop_ids, seed=args.seed)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        generate_batches = partial(generate, model, tokenizer, stop_ids, batch_size=args.batch_size)

    summary = {
        "config": {
            **vars(args),
            "output_dir": str(args.output_dir),
            "dtype": str(dtype),
            "decoding": "sampling" if use_loopres else "greedy",
            "sampling": sampling,
            "math_grader": "loopres",
        },
        "results": {},
    }
    for task in dict.fromkeys(args.tasks):
        print(f"评估 {task}", flush=True)
        samples = (args.samples_per_problem or LOOPRES_SAMPLES[task]) if use_loopres else 1
        if use_loopres and args.backend == "transformers":
            torch.manual_seed(args.seed)
        generate_rows = partial(
            generate_batches, enable_thinking=args.enable_thinking is True,
            sampling=sampling, samples=samples,
        )
        if task == "medqa":
            run_task = evaluate_medqa
        else:
            run_task = evaluate_math if task in MATH_TASKS else generate_code
        metrics = run_task(task, generate_rows, args, samples)
        summary["results"][task] = metrics
        write_json(args.output_dir / "summary.json", summary)
        print(json.dumps({task: metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
