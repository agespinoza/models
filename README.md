# models

One simple Python analysis model per day. Each model is a single self-contained script
using only the standard library, with a different topic every day.

From 2026-12-23 on, every model answers a real question with a real public dataset (a small
snapshot is stored in [data/](data), with its source and license in the docs) and can be reused
on your own CSV with `--csv`.

```bash
python3 models/<date>-<topic>.py
```

Every model has its own documentation in [docs/](docs) (`docs/<date>-<topic>.md`) with the
problem, idea, data, method, output, takeaways and limitations.

## Automation

The [Daily model](.github/workflows/daily-model.yml) workflow runs every day so the model is ready
before 05:00 Mountain Time (America/Denver, DST-aware) and on demand from the Actions tab. It picks a random pending topic from TOPICS.md and runs Copilot CLI
with the prompt in [.github/prompts/daily-model.md](.github/prompts/daily-model.md) to write the
script and its docs and update TOPICS.md. The workflow then checks that the new script runs and
commits the result. It needs a repository secret named `COPILOT_GITHUB_TOKEN`: a fine-grained
personal access token with the "Copilot Requests" permission.

See [TOPICS.md](TOPICS.md) for the full list of models done so far and the pending ideas.
