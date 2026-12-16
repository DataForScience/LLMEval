"""Eval gate for the support-ticket router.

Gate mode:      exit code 0 means pass, 1 means fail.
Baseline mode:  --write-baseline runs the prompt several times and writes the baseline file.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

LABELS = ["billing", "bug", "account_access", "feature_request", "data_privacy"]


def parse_label(reply):
    text = reply.lower().replace(" ", "_").replace("-", "_")
    hits = [(text.find(label), label) for label in LABELS if label in text]
    return min(hits)[1] if hits else "none"


def run_mock(tickets, shift, seed, run_id, base=3.5, difficulty_sd=3.0):
    """Offline stand-in for the router. Same item difficulties as the notebook."""
    n = len(tickets)
    difficulty = np.random.default_rng(seed).normal(0, difficulty_sd, n)
    p = 1 / (1 + np.exp(-(base + difficulty + shift)))
    rng = np.random.default_rng([seed, 999, run_id])
    correct = rng.random(n) < p
    true_idx = tickets["label"].map(LABELS.index).values
    wrong_idx = (true_idx + rng.integers(1, len(LABELS), n)) % len(LABELS)
    return [LABELS[i] for i in np.where(correct, true_idx, wrong_idx)]


def run_anthropic(tickets, prompt, model, temperature, workers=4):
    import anthropic
    client = anthropic.Anthropic()

    def classify(ticket):
        # SDK 1.x dropped temperature from messages.create(); extra_body still sends it.
        response = client.messages.create(
            model=model,
            max_tokens=100,
            extra_body={"temperature": temperature},
            messages=[{"role": "user", "content": prompt.format(ticket=ticket)}],
        )
        return parse_label("".join(b.text for b in response.content if b.type == "text"))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(classify, tickets["ticket"]))


def run_once(args, tickets, prompt, run_id):
    if args.backend == "mock":
        preds = run_mock(tickets, args.mock_shift, args.seed, run_id)
    else:
        preds = run_anthropic(tickets, prompt, args.model, args.temperature)
    preds = pd.Series(preds, index=tickets.index)
    return preds, (preds == tickets["label"]).astype(int).values


def write_baseline(args, tickets, prompt):
    runs = np.array([run_once(args, tickets, prompt, r)[1] for r in range(args.runs)])
    accuracy = runs.mean(axis=1)
    sd = float(accuracy.std(ddof=1))
    baseline = {
        "version": args.prompt,
        "runs": args.runs,
        "n_items": len(tickets),
        "accuracy_runs": accuracy.round(4).tolist(),
        "accuracy_mean": float(accuracy.mean()),
        "accuracy_sd": sd,
        "item_hit_rate": runs.mean(axis=0).round(3).tolist(),
        "tolerance": float(args.z * sd * np.sqrt(1 + 1 / args.runs)),
        "floor": args.floor,
    }
    with open(args.baseline, "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"Wrote {args.baseline}: mean {baseline['accuracy_mean']:.1%}, "
          f"tolerance {100 * baseline['tolerance']:.1f} points")


def write_report(path, baseline, accuracy, reasons, missed):
    verdict = "pass" if not reasons else "fail"
    lines = [
        f"## Eval gate: {verdict}",
        "",
        "| | Accuracy |",
        "|---|---|",
        f"| main, mean of {baseline['runs']} runs | {baseline['accuracy_mean']:.1%} |",
        f"| this pull request | {accuracy:.1%} |",
        f"| change | {100 * (accuracy - baseline['accuracy_mean']) + 0.0:+.1f} points |",
        f"| gate limit | {max(baseline['accuracy_mean'] - baseline['tolerance'], baseline['floor']):.1%} |",
        "",
    ]
    lines += [f"- {reason}" for reason in reasons]
    if len(missed):
        lines += ["", f"<details><summary>{len(missed)} tickets that main gets right and this run missed</summary>",
                  "", "| Ticket | Expected | Got |", "|---|---|---|"]
        lines += [f"| {r.ticket} | {r.label} | {r.pred} |" for r in missed.itertuples()]
        lines += ["", "</details>"]
    report = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(report)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a") as f:
            f.write(report)


def gate(args, tickets, prompt):
    with open(args.baseline) as f:
        baseline = json.load(f)
    preds, correct = run_once(args, tickets, prompt, run_id=1000)
    accuracy = correct.mean()
    drop = baseline["accuracy_mean"] - accuracy
    reasons = []
    if drop > baseline["tolerance"]:
        reasons.append(f"Accuracy fell {100 * drop:.1f} points. "
                       f"The tolerance is {100 * baseline['tolerance']:.1f} points.")
    if accuracy < baseline["floor"]:
        reasons.append(f"Accuracy {accuracy:.1%} is below the {baseline['floor']:.0%} floor.")
    reliable = np.array(baseline["item_hit_rate"]) >= 0.8
    missed = tickets[reliable & (correct == 0)].copy()
    missed["pred"] = preds[reliable & (correct == 0)]
    write_report(args.report, baseline, accuracy, reasons, missed)
    print(f"Accuracy {accuracy:.1%} against a baseline of {baseline['accuracy_mean']:.1%}")
    print("Gate passed." if not reasons else "Gate failed. " + " ".join(reasons))
    return 0 if not reasons else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tickets", default="evals/tickets.csv")
    parser.add_argument("--baseline", default="evals/baseline.json")
    parser.add_argument("--report", default="eval_report.md")
    parser.add_argument("--backend", choices=["mock", "anthropic"], default="anthropic")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--z", type=float, default=2.0)
    parser.add_argument("--floor", type=float, default=0.80)
    parser.add_argument("--mock-shift", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tickets = pd.read_csv(args.tickets)
    with open(args.prompt) as f:
        prompt = f.read()

    if args.write_baseline:
        write_baseline(args, tickets, prompt)
        return 0
    return gate(args, tickets, prompt)


if __name__ == "__main__":
    sys.exit(main())
