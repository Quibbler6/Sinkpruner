"""MMStar task utils, ported for lmms-eval 0.2.0 (self-contained MCQ letter extraction).

Dataset: Lin-Chen/MMStar (val split, 1500 samples). Schema: index, image, question
(with inlined options), answer (letter), category, l2_category.
"""
import logging
import re
import string
from collections import defaultdict

eval_logger = logging.getLogger("lmms-eval")

eval_type_dict = {
    "coarse perception": ["image scene and topic", "image style & quality", "image emotion"],
    "fine-grained perception": ["object counting", "recognition", "localization"],
    "instance reasoning": ["single-instance reasoning", "cross-instance attribute reasoning", "cross-instance relation reasoning"],
    "logical reasoning": ["code & sequence reasoning", "diagram reasoning", "common reasoning"],
    "science & technology": ["biology & chemistry & physics", "electronics & energy & mechanical eng.", "geography & earth science & agriculture"],
    "math": ["geometry", "numeric commonsense and calculation", "statistical reasoning"],
}

replace_prompt = " Please answer yes or no."


def mmstar_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def mmstar_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"].strip()
    if "pre_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["pre_prompt"] != "":
        question = question.replace(replace_prompt, "")
        question = f"{lmms_eval_specific_kwargs['pre_prompt']}{question}"
    if "post_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["post_prompt"] != "":
        question = question.replace(replace_prompt, "")
        question = f"{question}{lmms_eval_specific_kwargs['post_prompt']}"
    return question


def exact_match(pred, gt):
    """Extract the MCQ letter (A-D) from a free-form prediction and compare with gt."""
    gt_letter = gt.strip().upper()
    pred_letter = extract_mcq_letter(pred)
    return 1.0 if pred_letter == gt_letter else 0.0


def extract_mcq_letter(pred, choices=("A", "B", "C", "D")):
    """Deterministic MCQ letter extraction (greedy decoding + letter prompt makes the
    common case a bare letter; the patterns below cover the frequent wrappers)."""
    text = pred.strip()
    if text.upper() in choices:
        return text.upper()
    # "The answer is (A)" / "answer: A" / "(A)" / "A." / "A)" ...
    patterns = [
        r"[Aa]nswer\s*(?:is|:)?\s*\(?([A-D])\)?",
        r"^\(?([A-D])\)?[\.\,]?",
        r"\(([A-D])\)",
        r"\b([A-D])[\.\,]\s",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).upper()
    # last resort: first standalone letter occurrence
    for ch in text:
        if ch.upper() in choices:
            return ch.upper()
    return ""


def mmstar_process_results(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name, value: metric value
    """
    pred = results[0]
    gt = doc["answer"]

    score = exact_match(pred, gt)
    category = doc["category"]
    l2_category = doc["l2_category"]
    return {category: {"question_id": doc["index"], "l2_category": l2_category, "score": score}, "average": {"question_id": doc["index"], "l2_category": l2_category, "score": score}}


def mmstar_aggregate_results(results):
    """
    Args:
        results: a list of values returned by process_results
    Returns:
        A score
    """
    l2_category_scores = defaultdict(list)
    for result in results:
        score = result["score"]
        l2_category = result["l2_category"]
        l2_category_scores[l2_category].append(score)

    l2_category_avg_score = {}
    for l2_category, scores in l2_category_scores.items():
        avg_score = sum(scores) / len(scores)
        l2_category_avg_score[l2_category] = avg_score
        eval_logger.info(f"{l2_category}: {avg_score:.2f}")

    avg_score = sum(l2_category_avg_score.values()) / len(l2_category_avg_score)
    return avg_score
