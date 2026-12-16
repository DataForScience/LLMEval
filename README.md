# Build a Production-Grade LLM Eval Harness

![GitHub](https://img.shields.io/github/license/DataForScience/LLMEval)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/LLMEval)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/LLMEval)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/LLMEval)

[![Data For Science](https://img.shields.io/badge/Data_For_Science-Subscribe-blue)](https://data4sci.substack.com/)
[![Data Science Briefing](https://img.shields.io/badge/Data_Science_Briefing-Subscribe-blue)](https://data4sci.com/newsletter)
[![AI Engineering Cookbook](https://img.shields.io/badge/AI_Engineering_Cookbook-Coming_2027-orange)](https://www.data4sci.com/book/)
  
### Code and notebooks to accompany the live workshop: https://maven.com/bruno-goncalves/eval-harness by Data For Science.

Engineers who measure ship faster. Engineers who guess ship incidents.

In four hours you build a working LLM eval harness on [Inspect AI](https://inspect.aisi.org.uk/): frozen data splits, a three-layer judging pipeline, error bars on every metric, paired statistical tests, and a regression gate that blocks a pull request in GitHub Actions. You leave with this repository and a guide to run it on your own product data.

## Go deeper: the AI Engineering Cookbook

<a href="https://www.data4sci.com/book/"><img src="https://data4sci.com/assets/book/ai-engineering-cookbook-cover.jpg" alt="Cover of AI Engineering Cookbook by Bruno Gonçalves" width="200" align="right"></a>

This workshop grew into a chapter of the [**AI Engineering Cookbook**](https://www.data4sci.com/book/) (Pearson, coming 2027): eighteen end-to-end recipes for building AI systems that hold up in production.

Each chapter takes one real problem and builds a working solution in Python, with real data, code and an evaluation harness. The eight parts go from a single structured LLM call through RAG, pipelines, tool-using agents and multi-agent systems to self-hosting and fine-tuning. The book is framework-agnostic and everything runs on a laptop.

Evaluation gets its own part. If you enjoyed these two hours, start there:

- **Chapter 7: Eval Harness and Statistical Comparison**, the long form of this workshop
- **Chapter 8: Hallucination Detector for RAG Outputs**

[**Get notified at launch**](https://www.data4sci.com/book/). Pre-order links go out through the [Data Science Briefing](https://data4sci.com/newsletter) newsletter.

## Schedule

| Block | Notebook | What you build |
|---|---|---|
| 1 | [The Anatomy of a Production Eval Harness](<1. The Anatomy of a Production Eval Harness.ipynb>) | A first run of the harness, and a map of its parts |
| 2 | [Set Up MMLU for Calibration and Regression](<2. Set Up MMLU for Calibration and Regression.ipynb>) | A calibration split to tune on, and a regression split you never touch |
| 3 | [Build a Three-Layer Judging Pipeline](<3. Build a Three-Layer Judging Pipeline.ipynb>) | Exact match, rubric scoring, and an LLM judge calibrated against hand labels |
| 4 | [Error Bars on Every Metric](<4. Error Bars on Every Metric.ipynb>) | Bootstrap confidence intervals |
| 5 | [Paired Statistical Tests](<5. Paired Statistical Tests.ipynb>) | A `compare` command that gives a verdict on a prompt or model change |
| 6 | [A CLI Regression Suite in CI](<6. A CLI Regression Suite in CI.ipynb>) | Thresholds on the regression split, and a failing eval that blocks a merge |
| 7 | [Run the Harness on Your Own Product](<7. Run the Harness on Your Own Product.ipynb>) | The harness on a dataset that is not MMLU |

## Slides

The slides for the session are in [slides/](slides) as a PDF: [Build a Production-Grade LLM Eval Harness](<slides/Build a Production-Grade LLM Eval Harness.pdf>).

## Before the workshop

You need

- Intermediate Python, the command line, and git basics.
- Python 3.12 or newer.
- An API key from an LLM provider. The examples use Anthropic, and the code is provider agnostic.

Budget $3 to $8 of API spend for the session. That is a generous ceiling. On the default model, `claude-haiku-5-5`, one run of the 300-item regression split costs about four cents.

No GPU is needed. No statistics background is needed beyond averages.

## Setup

Install [uv](https://docs.astral.sh/uv/) if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository, install the dependencies and launch Jupyter:

```bash
git clone https://github.com/DataForScience/LLMEval.git
cd LLMEval
uv sync
uv run jupyter notebook
```

`uv sync` installs the versions pinned in `uv.lock`.

Check the install. Both commands run without an API key:

```bash
uv run python -m pytest -q
uv run python -m evalharness run --prompt prompts/mmlu.txt --split calibration --limit 20
```

The second command prints `Reusing the recorded run ...`. See "Recorded runs" below.

Then export the key for your provider and call the model yourself:

```bash
export ANTHROPIC_API_KEY=...
uv run python -m evalharness run --prompt prompts/mmlu.txt --split calibration --limit 20 --fresh
```

To use another provider, put the Inspect AI name of your model (`provider/model`) in `harness.json` and export that provider's API key.

## The harness

```
evalharness/
    data.py       MMLU loader, the calibration and regression splits      Block 2
    scorers.py    exact match, rubric, LLM judge                          Block 3
    stats.py      bootstrap intervals, paired bootstrap, McNemar          Blocks 4, 5
    runner.py     runs a prompt over a split with Inspect AI, records it  Block 1
    gate.py       thresholds and the pull request report                  Block 6
    cli.py        the command line
harness.json      the system under test: the model and its output token limit
thresholds.json   the gate thresholds
prompts/          prompt files, one per version, and two judge prompts
data/             the frozen splits, the hand labels for the judge, and in data/baselines/
                  the per-item results of the production prompt, read by the gate
runs/             recorded runs: the raw replies behind every number
tests/            offline tests for the harness itself
.github/workflows/eval-gate.yml    the CI gate
```

| Command | What it does |
|---|---|
| `python -m evalharness run --prompt prompts/mmlu.txt --out results/baseline.csv` | Run a prompt over the regression split. One row per item |
| `python -m evalharness run ... --judge prompts/judge_v2.txt` | Add the LLM judge as a third scoring layer |
| `python -m evalharness calibrate --judge prompts/judge_v2.txt` | Score a judge prompt against the hand labels |
| `python -m evalharness compare results/baseline.csv results/candidate.csv` | Paired comparison and verdict |
| `python -m evalharness gate --prompt prompts/mmlu.txt` | Run the regression suite. Exit code 1 blocks the merge |
| `python -m evalharness gate --prompt prompts/mmlu.txt --write-baseline` | Record a new baseline after a merge |
| `python -m evalharness data` | Download MMLU and rebuild both splits |

Add `--model`, `--max-tokens`, `--run-id` or `--fresh` to any command that runs a prompt.

## Recorded runs

Every run is recorded under `runs/` as the raw replies of the model. A run is identified by what went into it: the model, the exact text sent for every item, the token limit and a run id. Ask for the same run again and the harness reads the recording. Change the prompt, the model, the token limit or the items and it is a different run, so the model is called.

- The numbers in the notebooks are reproducible. They were recorded on `anthropic/claude-haiku-5-5` and replay on any machine at no cost.
- Nobody pays twice for the same run.
- The raw replies behind every reported number are in version control.

Scores are never recorded. They are recomputed from the replies every time, so a change to a scorer takes effect without a model call.

`--fresh` calls the model again and replaces the recording. `git checkout runs/` brings the original recordings back.

When the harness calls a model, Inspect AI also writes a full log to `logs/`. Browse them with `inspect view`.

## Lightning lessons

The `lightning/` folder has three free 30 minute lessons that preview the workshop: [Prove Your Prompt Change Actually Helped](lightning/prove-your-prompt-change), [Put Error Bars on Your LLM Metrics](lightning/put-error-bars), and [Stop Bad Merges with an LLM Eval Gate](lightning/eval-gate).

## Data

[MMLU](https://huggingface.co/datasets/cais/mmlu) (Hendrycks et al., 2021) is distributed under the MIT license. `data/mmlu_calibration.csv` and `data/mmlu_regression.csv` are fixed samples of its test set.

## Author

<table border="0">
 <tr>
	<td>
	  <img src="data/bgoncalves.png" alt="Bruno Gonçalves" width="150" height="150" style="border-radius: 50%; object-fit: cover;">
	</td>
	<td>
	  <h2>Bruno Gonçalves</h2>
	  <h3>Data For Science, Inc.</h3>
	  <p>
			Web: <a href="http://www.data4sci.com/">www.data4sci.com</a><br>
			Twitter/X: <a href="https://twitter.com/bgoncalves">@bgoncalves</a><br>
			LinkedIn: <a href="https://www.linkedin.com/in/bmtgoncalves/">@bmtgoncalves</a><br>
			Email: <a href="info@data4sci.com">info@data4sci.com</a><br>
			Schedule a Call: <a href="https://data4sci.com/call">https://data4sci.com/call</a>
	  </p>
	</td>
 </tr>
</table>
