# Contributing

Open an issue with the behavior you want to change. For a bug, include the recipe, your simulator and model versions, and the smallest command that reproduces it. For a new benchmark, model, or algorithm change, discuss the interface and experiment scope in the issue before opening a pull request.

Keep each pull request focused. Reuse the rollout pool, data format, and learner. Changes to SFT or Flow-GRPO belong in their corresponding algorithm files. Include the settings and checks you ran so reviewers can reproduce the result.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

If you change a simulator or distributed path, report the benchmark, checkpoint, backend, rank count, and number of complete optimizer updates. Share code and small reproducible fixtures in the pull request. Keep credentials, model weights, and raw experiment outputs outside Git.
