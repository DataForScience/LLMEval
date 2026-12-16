"""Error bars and paired tests.

Everything here takes plain arrays of per-item scores. Nothing knows about
models, prompts or Inspect, so the same functions work on any eval you own.
"""
import numpy as np
from scipy.stats import binomtest

N_BOOT = 10_000
SEED = 0


def bootstrap_ci(scores, level=0.95, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap interval for the mean of per-item scores.

    Resample the items with replacement, recompute the mean, repeat.
    Returns (mean, low, high).
    """
    scores = np.asarray(scores, dtype=float)
    # LAB 4 START -> return float(scores.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(scores), size=(n_boot, len(scores)))
    means = scores[index].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(scores.mean()), float(low), float(high)
    # LAB 4 END


def paired_bootstrap(a, b, level=0.95, n_boot=N_BOOT, seed=SEED):
    """Bootstrap interval for mean(b) - mean(a) on the same items.

    The resampling unit is the item, so each draw keeps a's and b's score for
    that item together. Returns (difference, low, high).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired scores must have the same length")
    return bootstrap_ci(b - a, level=level, n_boot=n_boot, seed=seed)


def mcnemar_exact(a, b):
    """Exact McNemar test for two sets of 0 / 1 scores on the same items.

    Only the items where a and b disagree carry information. Under "no real
    difference" each disagreement is a fair coin flip.
    Returns (b_wins, a_wins, p_value).
    """
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    # LAB 5 START -> return 0, 0, float("nan")
    b_wins = int((b & ~a).sum())
    a_wins = int((a & ~b).sum())
    if b_wins + a_wins == 0:
        return b_wins, a_wins, 1.0
    return b_wins, a_wins, float(binomtest(b_wins, b_wins + a_wins, 0.5).pvalue)
    # LAB 5 END


def compare(a, b, level=0.95, n_boot=N_BOOT, seed=SEED):
    """The full paired comparison of candidate b against baseline a.

    The test counts the items where b scored higher and the items where a did.
    For 0 / 1 scores that is McNemar's test. For fractional scores, such as the
    rubric, the same count is the sign test.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff, low, high = paired_bootstrap(a, b, level=level, n_boot=n_boot, seed=seed)
    b_wins, a_wins, p_value = mcnemar_exact(a > b, b > a)
    if low > 0:
        verdict = "B is better"
    elif high < 0:
        verdict = "B is worse"
    else:
        verdict = "No detectable difference"
    return {
        "n": int(len(a)),
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
        "diff": diff, "low": low, "high": high, "level": level,
        "b_wins": b_wins, "a_wins": a_wins, "p_value": p_value,
        "verdict": verdict,
    }


def agreement(human, judge):
    """Raw agreement and Cohen's kappa between two sets of pass / fail labels."""
    human, judge = np.asarray(human).astype(bool), np.asarray(judge).astype(bool)
    observed = float((human == judge).mean())
    expected = human.mean() * judge.mean() + (1 - human.mean()) * (1 - judge.mean())
    kappa = 1.0 if expected == 1 else float((observed - expected) / (1 - expected))
    return {
        "n": int(len(human)),
        "agreement": observed,
        "kappa": kappa,
        "false_pass": int((judge & ~human).sum()),   # judge passed what the human failed
        "false_fail": int((~judge & human).sum()),   # judge failed what the human passed
    }
