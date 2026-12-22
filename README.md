# models

One small, practical data-analysis model per day. Every model answers a real question with a
**real public dataset**, uses only the **Python standard library**, and can be reused on **your own
data**. A new model is generated automatically every morning, and a topic is never repeated.

## What you can use it for

- **Learn** how classic techniques (k-NN, A/B tests, bootstrap, clustering, forecasting, ...) work
  by reading short, dependency-free code and a doc that explains the idea and how to read the result.
- **Analyze your own data**: run any model on your CSV with `--csv`, no installation or setup.
- **Reuse the code**: each script has small, documented functions that take plain Python lists
  or dicts, so you can import them into your own project or notebook.
- **Compare techniques** on real problems: every model states the question, the data source and its
  limitations.
- **Teach or demo**: each model runs in seconds and prints a human-readable answer.

## Quick start

You only need Python 3. No packages to install.

```bash
git clone https://github.com/agespinoza/models.git
cd models
python3 models/2026-12-22-ab-test.py
```

The script reads the real data snapshot stored in [data/](data) and prints the answer to its question.

## Use it with your own data

Every model accepts `--csv` plus options to name the columns it needs. Run `--help` to see them:

```bash
python3 models/2026-12-22-ab-test.py --help
```

Example: compare conversion between two variants in your own file
(`group` column with the labels, `converted` column with 0/1):

```bash
python3 models/2026-12-22-ab-test.py --csv my-data.csv \
  --group-col group --outcome-col converted --control A --treatment B
```

Example: classify rows by the numeric columns of your file:

```bash
python3 models/2026-12-21-k-nearest-neighbors.py --csv my-data.csv \
  --label-col category --features price,weight,rating
```

## Use it as a library

Each script can be imported, so you can call its functions directly. Python modules cannot start
with a digit when imported with `import`, so load them by path:

```python
import importlib.util

spec = importlib.util.spec_from_file_location("ab_test", "models/2026-12-22-ab-test.py")
ab_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab_test)
```

Read the docstrings of the module to see which functions are available and what they expect.

## Repository layout

| Path | Contents |
|------|----------|
| [models/](models) | One script per day: `models/<date>-<topic>.py` |
| [docs/](docs) | One doc per model: question, who can use it, data source and license, method, how to run it, real output, how to read it, limitations |
| [data/](data) | Small snapshots (max 300 KB) of the public datasets, so every model runs offline |
| [TOPICS.md](TOPICS.md) | Models done so far (with their data source) and the pending ideas |

## Data and licenses

All datasets are public, need no API key and contain no personal data. The source, URL, license
and retrieval date of each dataset are listed in its doc under **Data**. If you reuse a dataset,
keep the attribution its license requires.

## Automation

The [Daily model](.github/workflows/daily-model.yml) workflow runs every day so the model is ready
before 05:00 Mountain Time (America/Denver, DST-aware), and on demand from the Actions tab. It
picks a random pending topic from [TOPICS.md](TOPICS.md) and runs Copilot CLI with the prompt in
[.github/prompts/daily-model.md](.github/prompts/daily-model.md) to write the script, download the
data snapshot, write the docs and update TOPICS.md. The workflow then checks that the new script
runs, that the data snapshot and docs exist and are within limits, and commits the result.

It needs a repository secret named `COPILOT_GITHUB_TOKEN`: a fine-grained personal access token with
the "Copilot Requests" permission.
