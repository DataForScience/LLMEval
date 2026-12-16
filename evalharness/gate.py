"""The regression gate.

Three checks on the regression split. All three must pass.

    accuracy_floor   exact-match accuracy is at least the floor
    rubric_floor     mean rubric score is at least the floor
    no_regression    the paired interval against the baseline is not entirely below zero

The floors catch a prompt that is plainly broken. The paired check catches a
prompt that is worse than what is in production, even when it clears the floors.
"""
import json
from pathlib import Path

from .runner import align
from .stats import bootstrap_ci, compare

DEFAULT_THRESHOLDS = {"accuracy_floor": 0.90, "rubric_floor": 0.95, "level": 0.95}


def load_thresholds(path):
    thresholds = dict(DEFAULT_THRESHOLDS)
    if path and Path(path).exists():
        thresholds.update(json.loads(Path(path).read_text()))
    return thresholds


def check(candidate, baseline, thresholds):
    """Run the three checks. Returns a dict with a `passed` flag and the numbers behind it."""
    level = thresholds["level"]
    accuracy, acc_low, acc_high = bootstrap_ci(candidate["exact"], level=level)
    rubric_mean = float(candidate["rubric"].mean())

    merged = align(baseline, candidate)
    paired = compare(merged["exact_a"], merged["exact_b"], level=level)

    checks = [
        {"name": "accuracy_floor",
         "passed": accuracy >= thresholds["accuracy_floor"],
         "detail": f"accuracy {accuracy:.1%} [{acc_low:.1%}, {acc_high:.1%}], floor {thresholds['accuracy_floor']:.0%}"},
        # LAB 6 START -> # Lab 6: add the rubric_floor and no_regression checks here.
        {"name": "rubric_floor",
         "passed": rubric_mean >= thresholds["rubric_floor"],
         "detail": f"rubric {rubric_mean:.1%}, floor {thresholds['rubric_floor']:.0%}"},
        {"name": "no_regression",
         "passed": paired["high"] >= 0,
         "detail": (f"change vs baseline {paired['diff']:+.1%} [{paired['low']:+.1%}, {paired['high']:+.1%}], "
                    f"{paired['b_wins']} fixed, {paired['a_wins']} broken, p = {paired['p_value']:.3f}")},
        # LAB 6 END
    ]
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "n": int(len(candidate)),
        "accuracy": accuracy,
        "baseline_accuracy": paired["mean_a"],
        "paired": paired,
        "broken_ids": merged.loc[(merged["exact_a"] == 1) & (merged["exact_b"] == 0), "id"].tolist(),
    }


def report(result, title="Eval gate"):
    """A Markdown report, ready to post on a pull request."""
    verdict = "PASS" if result["passed"] else "FAIL"
    lines = [
        f"## {title}: {verdict}",
        "",
        f"{result['n']} regression items. Baseline accuracy {result['baseline_accuracy']:.1%}, "
        f"this change {result['accuracy']:.1%}.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in result["checks"]:
        lines.append(f"| `{c['name']}` | {'pass' if c['passed'] else '**FAIL**'} | {c['detail']} |")
    if result["broken_ids"]:
        shown = ", ".join(f"`{i}`" for i in result["broken_ids"][:10])
        more = len(result["broken_ids"]) - 10
        lines += ["", f"Items the baseline got right and this change got wrong: {shown}"
                      + (f" and {more} more." if more > 0 else ".")]
    return "\n".join(lines) + "\n"
