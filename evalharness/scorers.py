"""The three-layer judging pipeline.

Layer 1  exact_match   Is the ANSWER letter the target? Free, deterministic.
Layer 2  rubric        Did the reply honour the output contract? Free, deterministic.
Layer 3  llm_judge     Does the REASON justify the answer? Costs a model call.
                       Only trusted after calibration against hand labels.

Each layer is a plain function first and an Inspect scorer second. The plain
functions are what the tests and the notebooks call.
"""
import re

from inspect_ai.model import get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, mean, scorer, stderr

ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*\(?([A-D])\)?\.?\s*$", re.MULTILINE)
REASON_LINE = re.compile(r"^\s*REASON:\s*(\S.*)$", re.MULTILINE)
GRADE_LINE = re.compile(r"GRADE:\s*(PASS|FAIL)", re.IGNORECASE)
MAX_REASON_WORDS = 40


# ---------------------------------------------------------------- Layer 1
def parse_answer(response):
    """Return the letter on the ANSWER line, or None if there is not exactly one."""
    letters = ANSWER_LINE.findall(response or "")
    return letters[0] if len(letters) == 1 else None


def exact(response, target):
    """1 if the parsed letter equals the target, else 0. An unreadable reply scores 0."""
    return int(parse_answer(response) == target)


# ---------------------------------------------------------------- Layer 2
def rubric_checks(response):
    """Four pass / fail checks on the output contract."""
    response = response or ""
    reasons = REASON_LINE.findall(response)
    lines = [line for line in response.splitlines() if line.strip()]
    # LAB 3 START -> return {"has_answer": parse_answer(response) is not None}
    return {
        "has_answer": parse_answer(response) is not None,
        "has_reason": len(reasons) == 1,
        "reason_is_short": len(reasons) == 1 and len(reasons[0].split()) <= MAX_REASON_WORDS,
        "nothing_else": len(lines) == 2,
    }
    # LAB 3 END


def rubric(response):
    """Fraction of rubric checks passed, from 0.0 to 1.0."""
    checks = rubric_checks(response)
    return sum(checks.values()) / len(checks)


# ---------------------------------------------------------------- Layer 3
def parse_grade(judge_reply):
    """Return True for PASS, False for FAIL, None if the judge broke its own contract."""
    grades = GRADE_LINE.findall(judge_reply or "")
    return grades[-1].upper() == "PASS" if grades else None


async def judge_one(judge, template, question, target, response):
    """Ask the judge model for one verdict."""
    prompt = (template.replace("{question}", question)
                      .replace("{target}", target)
                      .replace("{response}", response))
    output = await judge.generate(prompt)
    return parse_grade(output.completion), output.completion


# ---------------------------------------------------------------- Inspect scorers
@scorer(metrics=[accuracy(), stderr()])
def exact_match():
    async def score(state, target):
        response = state.output.completion
        answer = parse_answer(response)
        return Score(value=CORRECT if answer == target.text else INCORRECT,
                     answer=answer or "", explanation=response)
    return score


@scorer(metrics=[mean(), stderr()])
def rubric_score():
    async def score(state, target):
        response = state.output.completion
        checks = rubric_checks(response)
        failed = [name for name, ok in checks.items() if not ok]
        return Score(value=rubric(response), explanation="failed: " + (", ".join(failed) or "none"),
                     metadata=checks)
    return score


@scorer(metrics=[accuracy(), stderr()])
def llm_judge(template, model=None):
    """Layer 3 as an Inspect scorer. `model` is a model name or a Model object."""
    async def score(state, target):
        judge = get_model(model) if model is None or isinstance(model, str) else model
        verdict, reply = await judge_one(judge, template, state.metadata["question_block"],
                                         target.text, state.output.completion)
        return Score(value=CORRECT if verdict else INCORRECT, explanation=reply,
                     metadata={"judge_parsed": verdict is not None})
    return score
