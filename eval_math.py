from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify


LOOPRES_EXTRACTION = [
    LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            nits=False, malformed_operators=False, basic_latex=True, boxed="all", units=True,
        ),
        boxed_match_priority=0,
        try_extract_without_anchor=False,
    ),
    ExprExtractionConfig(),
]


def score_loopres(gold, response):
    """用 LoopRes 的 Math-Verify 配置提取整段回复并判分。"""
    # 项目使用的 OlympiadBench 将参考答案存为列表。
    if isinstance(gold, list):
        gold = ", ".join(gold)
    reference = str(gold).strip()
    if not reference.startswith("$"):
        reference = f"${reference}$"
    target = parse(reference, extraction_config=[LatexExtractionConfig()])

    predicted = parse(
        response, extraction_config=LOOPRES_EXTRACTION, extraction_mode="first_match"
    )
    if not predicted:
        return None, False
    # 判分使用解析结果，JSONL 保存可阅读、可序列化的答案文本。
    return str(predicted[0]), verify(target, predicted)
