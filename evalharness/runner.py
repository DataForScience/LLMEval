"""Run one prompt over one split and return one row per item.

This is the only module that talks to Inspect AI. Inspect owns the model
calls, the concurrency, the retries and the logs. The harness owns the data
splits, the scorers and the statistics.

Recorded runs
-------------
Every run is recorded under runs/ as the raw replies of the model. A run is
identified by what went into it: the model, the exact text sent for every item,
the generation settings and the run id. Ask for the same run again and the
harness reads the recording instead of calling the model. Change the prompt,
the model or the items and it is a different run, so the model is called.

That gives three properties a production harness needs:

    reproducible   the same inputs always give the same table
    cheap          nobody pays twice for the same run
    auditable      the raw replies behind every number are in version control

Scores are never stored. They are recomputed from the recorded replies each
time, so a change to a scorer takes effect without a single model call.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.solver import generate, solver

from .data import ROOT, format_question, load_split
from .scorers import exact, exact_match, llm_judge, parse_answer, parse_grade, rubric, rubric_score

RUNS = ROOT / "runs"
LOG_DIR = ROOT / "logs"
CONFIG = ROOT / "harness.json"

# Room for the judge's verdict and for any reasoning it does first.
JUDGE_MAX_TOKENS = 4096


def load_config(path=CONFIG):
    """The system under test: which model, and how many tokens it may spend per reply.

    Both live in harness.json, under version control, so changing either one is
    a pull request that the gate runs on. HARNESS_MODEL overrides the model.
    """
    config = {"model": "anthropic/claude-haiku-5-5", "max_tokens": 4096}
    if Path(path).exists():
        config.update(json.loads(Path(path).read_text()))
    config["model"] = os.environ.get("HARNESS_MODEL") or config["model"]
    return config


def read_prompt(path):
    return Path(path).read_text().replace("\r\n", "\n").strip()


# ---------------------------------------------------------------- recordings
def run_key(**parts):
    """A short fingerprint of everything that defines a run."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _slug(text):
    return re.sub(r"[^A-Za-z0-9.]+", "-", str(text)).strip("-")


def find_recording(key, runs_dir=RUNS):
    matches = sorted(Path(runs_dir).glob(f"*__{key}.csv"))
    return matches[0] if matches else None


def _read_recording(path):
    record = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ("input_tokens", "output_tokens"):
        if column in record:
            record[column] = pd.to_numeric(record[column], errors="coerce").fillna(0).astype(int)
    return record


def _write_recording(record, name, key, runs_dir=RUNS):
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    old = find_recording(key, runs_dir)
    if old is not None:
        old.unlink()
    path = runs_dir / f"{name}__{key}.csv"
    record.to_csv(path, index=False)
    return path


def _say(quiet, message):
    if not quiet:
        print(message)


def _relative(path):
    try:
        return Path(path).relative_to(ROOT)
    except ValueError:
        return Path(path)


# ---------------------------------------------------------------- Inspect tasks
def _samples(table, prompt=None):
    samples = []
    for row in table.to_dict("records"):
        block = format_question(row)
        samples.append(Sample(
            id=row["id"],
            input=block if prompt is None else prompt.replace("{question}", block),
            target=row["target"],
            metadata={"subject": row["subject"], "question_block": block},
        ))
    return samples


def build_task(table, prompt, judge_template=None, judge_model=None, name="mmlu"):
    """Turn a split and a prompt into an Inspect Task with the scoring layers attached."""
    if "{question}" not in prompt:
        raise ValueError("the prompt must contain the {question} placeholder")
    scorers = [exact_match(), rubric_score()]
    if judge_template is not None:
        scorers.append(llm_judge(judge_template, judge_model))
    return Task(dataset=MemoryDataset(_samples(table, prompt)), solver=generate(), scorer=scorers, name=name)


@solver
def replay(responses):
    """Put recorded replies back into an eval, so scorers can run on them.

    The model under test is not called. This is how the judge grades replies
    that were generated earlier, and how it grades the hand-labelled set.
    """
    async def solve(state, generate):
        state.output = ModelOutput.from_content("recorded", responses[str(state.sample_id)])
        state.messages.append(state.output.message)
        return state
    return solve


def _run_inspect(task, model, max_tokens, log_dir):
    log = inspect_eval(task, model=model, log_dir=str(log_dir), display="none", max_tokens=max_tokens)[0]
    if log.status != "success":
        raise RuntimeError(f"eval finished with status {log.status}: {log.error}")
    return log


# ---------------------------------------------------------------- the two passes
def generate_pass(table, prompt, model, max_tokens, run_id=0, fresh=False, name="run", quiet=False,
                  runs_dir=RUNS, log_dir=LOG_DIR):
    """Get the model's reply to every item, from a recording if there is one.

    Returns a table with id, response, stop_reason, input_tokens, output_tokens.
    """
    if "{question}" not in prompt:
        raise ValueError("the prompt must contain the {question} placeholder")
    inputs = [prompt.replace("{question}", format_question(row)) for row in table.to_dict("records")]
    key = run_key(kind="generate", model=model, inputs=inputs, max_tokens=max_tokens, run_id=run_id)

    path = find_recording(key, runs_dir)
    if path is not None and not fresh:
        _say(quiet, f"Reusing the recorded run {_relative(path)}")
        return _read_recording(path)

    _say(quiet, f"Calling {model} on {len(table)} items")
    log = _run_inspect(build_task(table, prompt, name=name), model, max_tokens, log_dir)
    rows = []
    for sample in log.samples:
        usage = sample.output.usage
        rows.append({
            "id": str(sample.id),
            "response": sample.output.completion,
            "stop_reason": sample.output.stop_reason,
            "input_tokens": usage.input_tokens if usage else 0,
            "output_tokens": usage.output_tokens if usage else 0,
        })
    record = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    path = _write_recording(record, f"{name}__{_slug(model)}__t{max_tokens}__r{run_id}", key, runs_dir)
    _say(quiet, f"Recorded as {_relative(path)}")
    return record


def judge_pass(table, responses, template, model, fresh=False, name="judge", quiet=False,
               runs_dir=RUNS, log_dir=LOG_DIR):
    """Get the judge's reply for every response, from a recording if there is one.

    `responses` maps item id to the reply being graded. Returns id, judge_reply.
    """
    rows = table.to_dict("records")
    items = [[format_question(row), row["target"], responses[row["id"]]] for row in rows]
    key = run_key(kind="judge", model=model, template=template, items=items, max_tokens=JUDGE_MAX_TOKENS)

    path = find_recording(key, runs_dir)
    if path is not None and not fresh:
        _say(quiet, f"Reusing the recorded judge run {_relative(path)}")
        return _read_recording(path)

    _say(quiet, f"Calling the judge {model} on {len(table)} replies")
    task = Task(dataset=MemoryDataset(_samples(table)), solver=replay(responses),
                scorer=[exact_match(), rubric_score(), llm_judge(template, model)], name=name)
    log = _run_inspect(task, model, JUDGE_MAX_TOKENS, log_dir)
    record = pd.DataFrame([{"id": str(sample.id), "judge_reply": sample.scores["llm_judge"].explanation}
                           for sample in log.samples]).sort_values("id").reset_index(drop=True)
    path = _write_recording(record, f"{name}__{_slug(model)}", key, runs_dir)
    _say(quiet, f"Recorded as {_relative(path)}")
    return record


# ---------------------------------------------------------------- one run
def score_responses(table, record):
    """Layers 1 and 2: turn recorded replies into one scored row per item."""
    frame = table[["id", "subject", "target"]].merge(record, on="id", validate="one_to_one")
    if len(frame) != len(table):
        raise ValueError("the recording does not cover every item")
    frame["answer"] = [parse_answer(response) or "" for response in frame["response"]]
    frame["exact"] = [exact(response, target) for response, target in zip(frame["response"], frame["target"])]
    frame["rubric"] = [rubric(response) for response in frame["response"]]
    return frame


def run_eval(prompt, split="regression", model=None, dataset="mmlu", judge=None, judge_model=None,
             max_tokens=None, limit=None, run_id=0, fresh=False, quiet=False):
    """Run the harness once.

    prompt       path to a prompt file with a {question} placeholder
    split        "calibration" or "regression"
    model        an Inspect AI model name. Defaults to the one in harness.json
    judge        path to a judge prompt file. None skips layer 3
    judge_model  model for the judge. Defaults to `model`
    max_tokens   output token limit per reply. Defaults to the one in harness.json
    limit        only the first `limit` items
    run_id       a label for repeated runs. Each id is recorded separately
    fresh        call the model even if this run is already recorded

    Returns a DataFrame with one row per item: id, subject, target, response,
    stop_reason, input_tokens, output_tokens, answer, exact, rubric and, if a
    judge ran, judge and judge_reply.
    """
    config = load_config()
    model = model or config["model"]
    max_tokens = max_tokens or config["max_tokens"]
    table = load_split(split, dataset)
    if limit:
        table = table.head(limit)
    name = f"{dataset}-{split}" + (f"-n{len(table)}" if limit else "") + f"__{Path(prompt).stem}"

    record = generate_pass(table, read_prompt(prompt), model, max_tokens, run_id=run_id, fresh=fresh,
                           name=name, quiet=quiet)
    frame = score_responses(table, record)

    if judge:
        replies = judge_pass(table, dict(zip(frame["id"], frame["response"])), read_prompt(judge),
                             judge_model or model, fresh=fresh,
                             name=f"{name}__{_slug(model)}__r{run_id}__{Path(judge).stem}", quiet=quiet)
        verdicts = dict(zip(replies["id"], replies["judge_reply"]))
        frame["judge"] = [int(parse_grade(verdicts[item]) is True) for item in frame["id"]]
        frame["judge_reply"] = [verdicts[item] for item in frame["id"]]
    return frame


# ---------------------------------------------------------------- result files
def save(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def load(path):
    return pd.read_csv(path, dtype={"id": str, "answer": str, "response": str}, keep_default_na=False)


def align(a, b):
    """Join two runs on item id. Raises if they do not cover the same items."""
    merged = a.merge(b, on="id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError(f"runs do not cover the same items: {len(a)} vs {len(b)}, {len(merged)} shared")
    return merged
