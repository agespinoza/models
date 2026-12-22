# models

One simple Python analysis model per day. Each model is a single self-contained script
using only the standard library, with a different topic every day.

```bash
python3 models/<date>-<topic>.py
```

Every model has its own documentation in [docs/](docs) (`docs/<date>-<topic>.md`) with the
problem, idea, data, method, output, takeaways and limitations.

## Automation

The [Daily model](.github/workflows/daily-model.yml) workflow runs every day at 15:00 UTC (and on
demand from the Actions tab). It runs [scripts/generate_model.py](scripts/generate_model.py), which
picks a random pending topic from TOPICS.md, asks GitHub Models to write the script and its docs,
checks that the script runs, updates TOPICS.md and commits the result. It authenticates with the
workflow's `GITHUB_TOKEN`, so no API key is needed.

See [TOPICS.md](TOPICS.md) for the full list of models done so far and the pending ideas.
