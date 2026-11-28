import re

from math_verify import LatexExtractionConfig, parse, verify


def final_answer(response):
    """只提取最终答案，支持包含分数等嵌套花括号的 boxed。"""
    text = response.rsplit("</think>", 1)[-1].strip()
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index].strip() or None
        return None

    line = text.rsplit("\n", 1)[-1].strip().strip("*").strip()
    explicit = re.fullmatch(
        r"(?:(?:therefore|thus|hence|so)[,\s]+)?"
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*)(.+)",
        line,
        re.I,
    )
    if explicit:
        return explicit[1].strip().rstrip(".").strip("* ") or None
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?\.?|\$+[^$]+\$+|\\\(.+\\\)", line):
        return line.rstrip(".")
    return None


def parse_answer(answer):
    expression = answer.strip().strip("$").strip()
    if expression.startswith(r"\(") and expression.endswith(r"\)"):
        expression = expression[2:-2]
    return parse(
        rf"\boxed{{{expression}}}",
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        extraction_mode="first_match",
        fallback_mode="no_fallback",
    )


def split_answers(answer):
    """逗号仅在最外层分隔答案，坐标、区间和集合保留为一个答案。"""
    parts = []
    start = depth = 0
    for index, character in enumerate(answer):
        if character in "([{":
            depth += 1
        elif character in ")]}" and depth:
            depth -= 1
        elif character in ",，" and depth == 0:
            parts.append(answer[start:index].strip())
            start = index + 1
    return parts + [answer[start:].strip()]


def equivalent(gold, prediction, tolerance=None):
    reference, candidate = parse_answer(gold), parse_answer(prediction)
    if reference and candidate:
        if tolerance is not None:
            expected, answer = reference[0], candidate[0]
            if (
                expected.is_number
                and expected.is_real
                and answer.is_number
                and answer.is_real
            ):
                return abs(float(expected - answer)) <= tolerance
        return verify(reference, candidate)
    # 部分题目的参考答案是纯文本，例如 yes 或 no。
    return (
        bool(gold.strip()) and gold.strip().casefold() == prediction.strip().casefold()
    )


def match_all(references, predictions, tolerance):
    if len(references) != len(predictions) or not all(predictions):
        return False
    matches = [
        [equivalent(gold, pred, tolerance) for pred in predictions]
        for gold in references
    ]
    assigned = {}

    # 每个预测只能使用一次，避免只答中其中一项或重复作答也通过。
    def assign(gold_index, visited):
        for index, match in enumerate(matches[gold_index]):
            if match and index not in visited:
                visited.add(index)
                if index not in assigned or assign(assigned[index], visited):
                    assigned[index] = gold_index
                    return True
        return False

    return all(assign(index, set()) for index in range(len(references)))


def score_math(task, row, answer):
    if not answer:
        return False
    if task in {"aime25", "aime26"}:
        integer = answer.strip().strip("$").strip()
        if integer.startswith(r"\(") and integer.endswith(r"\)"):
            integer = integer[2:-2].strip()
        return bool(re.fullmatch(r"[0-9]{1,3}", integer)) and int(integer) == int(
            row["answer"]
        )
    if task == "olympiadbench":
        gold = row["final_answer"]
        tolerance = float(row["error"]) if row.get("error") else None
        if row["is_multiple_answer"]:
            references = [part for value in gold for part in split_answers(value)]
            return match_all(references, split_answers(answer), tolerance)
        return any(equivalent(value, answer, tolerance) for value in gold)
    return equivalent(str(row["answer"]), answer)
