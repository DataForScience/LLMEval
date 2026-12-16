"""Command line for the harness.

    python -m evalharness data
    python -m evalharness run       --prompt prompts/mmlu.txt --out results/baseline.csv
    python -m evalharness compare   results/baseline.csv results/candidate.csv
    python -m evalharness calibrate --judge prompts/judge_v2.txt
    python -m evalharness gate      --prompt prompts/mmlu.txt

The model under test and its output token limit come from harness.json.
Override them for one command with --model and --max-tokens, or set
HARNESS_MODEL. Set HARNESS_JUDGE_MODEL to use a different model as the judge.

Runs are recorded under runs/. A run whose prompt, model and items are
unchanged is read back from its recording. Pass --fresh to call the model again.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

from . import gate as gate_module
from .data import DATA, ROOT, build_mmlu, load_split
from .runner import align, judge_pass, load, load_config, read_prompt, run_eval, save
from .scorers import parse_grade
from .stats import agreement, bootstrap_ci, compare

DEFAULT_JUDGE_MODEL = os.environ.get("HARNESS_JUDGE_MODEL")
BASELINE = DATA / "baselines" / "mmlu_regression.csv"
THRESHOLDS = ROOT / "thresholds.json"


def summary(frame):
    """One line per metric, each with its interval."""
    lines = []
    for column in ["exact", "rubric", "judge"]:
        if column in frame:
            mean, low, high = bootstrap_ci(frame[column])
            lines.append(f"{column:<7}{mean:6.1%}   95% CI [{low:.1%}, {high:.1%}]")
    return "\n".join(lines)


def tokens(frame):
    """Tokens used by the model under test, as (input, output)."""
    return int(frame["input_tokens"].sum()), int(frame["output_tokens"].sum())


def cmd_data(args):
    calibration, regression = build_mmlu()
    print(f"Wrote {len(calibration)} calibration and {len(regression)} regression items to {DATA}")
    return 0


def cmd_run(args):
    frame = run_eval(args.prompt, split=args.split, model=args.model, dataset=args.dataset,
                     judge=args.judge, judge_model=args.judge_model, max_tokens=args.max_tokens,
                     limit=args.limit, run_id=args.run_id, fresh=args.fresh)
    tokens_in, tokens_out = tokens(frame)
    print(f"\n{args.prompt} on {args.dataset}/{args.split}, model {args.model}, n = {len(frame)}")
    print(summary(frame))
    print(f"tokens  {tokens_in:,} in, {tokens_out:,} out")
    if args.out:
        print(f"Saved {save(frame, args.out)}")
    return 0


def cmd_compare(args):
    merged = align(load(args.a), load(args.b))
    result = compare(merged[f"{args.metric}_a"], merged[f"{args.metric}_b"], level=args.level)
    print(f"A = {args.a}\nB = {args.b}\nmetric = {args.metric}, n = {result['n']} paired items\n")
    print(f"A {result['mean_a']:.1%}    B {result['mean_b']:.1%}")
    print(f"B - A = {result['diff']:+.1%}   {args.level:.0%} CI [{result['low']:+.1%}, {result['high']:+.1%}]")
    if args.metric == "rubric":
        print(f"B scored higher on {result['b_wins']} items, lower on {result['a_wins']}. Sign test p = {result['p_value']:.4f}")
    else:
        print(f"B fixed {result['b_wins']} items, broke {result['a_wins']}. McNemar exact p = {result['p_value']:.4f}")
    print(f"\nVerdict: {result['verdict']}")
    return 0


def calibrate(judge_prompt, model=None, labels_path=DATA / "judge_labels.csv",
              dataset="mmlu", fresh=False, quiet=False):
    """Score a judge prompt against the hand labels. Returns (stats, per-item table)."""
    model = model or load_config()["model"]
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    questions = load_split("calibration", dataset)
    table = questions[questions["id"].isin(labels["id"])]
    if len(table) != len(labels):
        raise ValueError("every labelled id must be a calibration item, and appear once")

    replies = judge_pass(table, dict(zip(labels["id"], labels["response"])), read_prompt(judge_prompt),
                         model, fresh=fresh, name=f"{dataset}-labels__{Path(judge_prompt).stem}", quiet=quiet)
    reply = dict(zip(replies["id"], replies["judge_reply"]))
    verdicts = [parse_grade(reply[item]) for item in labels["id"]]
    labels["judge"] = ["pass" if verdict else "fail" for verdict in verdicts]
    labels["judge_reply"] = [reply[item] for item in labels["id"]]
    labels["unparsed"] = [verdict is None for verdict in verdicts]
    stats = agreement(labels["human"] == "pass", labels["judge"] == "pass")
    stats["unparsed"] = int(labels["unparsed"].sum())
    return stats, labels


def cmd_calibrate(args):
    stats, labels = calibrate(args.judge, model=args.judge_model or args.model, labels_path=args.labels,
                              dataset=args.dataset, fresh=args.fresh)
    print(f"\n{args.judge} against {stats['n']} hand labels")
    print(f"agreement {stats['agreement']:.1%}   kappa {stats['kappa']:.2f}")
    print(f"false pass {stats['false_pass']}   false fail {stats['false_fail']}   unparsed {stats['unparsed']}")
    wrong = labels[labels["human"] != labels["judge"]]
    for row in wrong.itertuples():
        print(f"  {row.id}: human {row.human}, judge {row.judge}. {row.note}")
    ok = stats["agreement"] >= args.min_agreement
    print(f"\n{'OK' if ok else 'NOT CALIBRATED'}: target agreement is {args.min_agreement:.0%}")
    return 0 if ok else 1


def cmd_gate(args):
    candidate = run_eval(args.prompt, split="regression", model=args.model, dataset=args.dataset,
                         max_tokens=args.max_tokens, run_id=args.run_id, fresh=args.fresh)
    if args.write_baseline:
        print(f"Wrote baseline {save(candidate, args.baseline)}")
        print(summary(candidate))
        return 0
    if not Path(args.baseline).exists():
        print(f"No baseline at {args.baseline}. Run with --write-baseline on the default branch first.")
        return 2
    result = gate_module.check(candidate, load(args.baseline), gate_module.load_thresholds(args.thresholds))
    text = gate_module.report(result, title=f"Eval gate for `{args.prompt}`")
    print()
    print(text)
    if args.report:
        Path(args.report).write_text(text)
    return 0 if result["passed"] else 1


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m evalharness", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def model_options(p):
        p.add_argument("--model", default=load_config()["model"], help="an Inspect AI model name")
        p.add_argument("--max-tokens", type=int, default=None, help="output token limit per reply")
        p.add_argument("--dataset", default="mmlu")
        p.add_argument("--run-id", type=int, default=0, help="label for a repeated run. Each id is recorded separately")
        p.add_argument("--fresh", action="store_true", help="call the model even if this run is recorded")

    p = sub.add_parser("data", help="download MMLU and rebuild both splits")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("run", help="run a prompt over a split")
    p.add_argument("--prompt", required=True)
    p.add_argument("--split", default="regression", choices=["calibration", "regression"])
    p.add_argument("--judge", help="judge prompt file. Omit to skip layer 3")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", help="CSV for the per-item results")
    model_options(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="paired comparison of two result files")
    p.add_argument("a", help="baseline results CSV")
    p.add_argument("b", help="candidate results CSV")
    p.add_argument("--metric", default="exact", choices=["exact", "rubric", "judge"])
    p.add_argument("--level", type=float, default=0.95)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("calibrate", help="score a judge prompt against the hand labels")
    p.add_argument("--judge", required=True)
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--labels", default=str(DATA / "judge_labels.csv"))
    p.add_argument("--min-agreement", type=float, default=0.90)
    model_options(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("gate", help="run the regression suite. Exit code 1 blocks the merge")
    p.add_argument("--prompt", required=True)
    p.add_argument("--baseline", default=str(BASELINE))
    p.add_argument("--thresholds", default=str(THRESHOLDS))
    p.add_argument("--report", help="write the Markdown report to this file")
    p.add_argument("--write-baseline", action="store_true")
    model_options(p)
    p.set_defaults(func=cmd_gate)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as error:
        # Inspect raises this when a provider package or API key is missing.
        if type(error).__name__ != "PrerequisiteError":
            raise
        print(re.sub(r"\[/?[a-z]+\]", "", str(getattr(error, "message", error))))
        print("\nThis run is not recorded under runs/, so it needs a live model call. "
              "Export the API key for the provider named in --model and try again.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
