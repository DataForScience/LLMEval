"""Datasets for the harness.

The harness only needs a table with these columns:

    id        unique string, stable across runs
    subject   any grouping label (used for stratified splits and breakdowns)
    question  the text shown to the model
    A, B, C, D  the four options
    target    the correct letter

`load_split` returns that table. To run the harness on your own product,
write a loader that returns the same columns and register it in LOADERS.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MMLU_URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"
LETTERS = ["A", "B", "C", "D"]
COLUMNS = ["id", "subject", "question", *LETTERS, "target"]

SPLIT_SEED = 20261216
N_CALIBRATION = 100
N_REGRESSION = 300


def download_mmlu(source=MMLU_URL):
    """Read the full MMLU test set (14,042 questions, 57 subjects)."""
    raw = pd.read_parquet(source)
    table = pd.DataFrame({
        "subject": raw["subject"],
        "question": raw["question"].str.strip(),
    })
    for i, letter in enumerate(LETTERS):
        table[letter] = raw["choices"].map(lambda options: str(options[i]).strip())
    table["target"] = raw["answer"].map(lambda i: LETTERS[i])
    table.insert(0, "id", [f"mmlu-{i:05d}" for i in range(len(table))])
    return table[COLUMNS]


def stratified_sample(table, n, seed):
    """Sample n rows, spread as evenly as possible over subjects."""
    shuffled = table.sample(frac=1, random_state=seed)
    rank = shuffled.groupby("subject").cumcount()
    order = shuffled.assign(_rank=rank).sort_values("_rank", kind="stable")
    return order.head(n).drop(columns="_rank").sort_values("id").reset_index(drop=True)


def make_splits(table, n_calibration=N_CALIBRATION, n_regression=N_REGRESSION, seed=SPLIT_SEED):
    """Cut two disjoint splits.

    calibration  the split you are allowed to look at. Tune prompts and judges here.
    regression   the split you never tune on. The CI gate reads only this one.
    """
    regression = stratified_sample(table, n_regression, seed)
    rest = table[~table["id"].isin(regression["id"])]
    calibration = stratified_sample(rest, n_calibration, seed + 1)
    assert not set(calibration["id"]) & set(regression["id"]), "splits overlap"
    return calibration, regression


def build_mmlu(source=MMLU_URL, data_dir=DATA):
    """Download MMLU and write both splits to data/. Run once, then commit the files."""
    calibration, regression = make_splits(download_mmlu(source))
    calibration.to_csv(data_dir / "mmlu_calibration.csv", index=False)
    regression.to_csv(data_dir / "mmlu_regression.csv", index=False)
    return calibration, regression


def load_mmlu(split, data_dir=DATA):
    path = Path(data_dir) / f"mmlu_{split}.csv"
    if not path.exists():
        build_mmlu(data_dir=Path(data_dir))
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# Register your own loader here. See "7. Run the Harness on Your Own Product.ipynb".
LOADERS = {"mmlu": load_mmlu}


def load_split(split, dataset="mmlu"):
    """Return one split of one dataset as a table with the harness columns."""
    if split not in ("calibration", "regression"):
        raise ValueError(f"split must be 'calibration' or 'regression', got {split!r}")
    table = LOADERS[dataset](split)
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{dataset}/{split} is missing columns: {missing}")
    if table["id"].duplicated().any():
        raise ValueError(f"{dataset}/{split} has duplicate ids")
    if not table["target"].isin(LETTERS).all():
        raise ValueError(f"{dataset}/{split} has targets outside {LETTERS}")
    return table[COLUMNS].reset_index(drop=True)


def format_question(row):
    """The question block that replaces {question} in a prompt file."""
    options = "\n".join(f"{letter}) {row[letter]}" for letter in LETTERS)
    return f"{row['question']}\n\n{options}".replace("\r\n", "\n")
