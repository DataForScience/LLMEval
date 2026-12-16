"""A small production-style LLM eval harness built on Inspect AI.

Modules, in the order the workshop builds them:

    data      MMLU loader and the calibration / regression splits   (Block 2)
    scorers   exact match, rubric, LLM judge                        (Block 3)
    stats     bootstrap intervals and paired tests                  (Blocks 4, 5)
    runner    run a prompt over a split, record it, one row per item (Block 1)
    gate      thresholds on the regression split                    (Block 6)
    cli       python -m evalharness run | compare | calibrate | gate
"""

__version__ = "1.0.0"
