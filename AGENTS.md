## Project

- `SPEC.md` and the provided tests define the Lab 8 `activity` package API. Use the spec's 100-sample default step; `messy_pipeline.py` advances by 50.

## Commands

- From the repo root, match CI (Python 3.12): `pip install -e ".[dev]"`, then `python -m pytest -q`. `opencode.json` preapproves the exact full-suite command.
- Run `python -m pytest -q tests/test_repo.py` for repository checks. For cleaning, use `python -m pytest -q tests/test_pipeline.py -k prepare` once all five modules can be imported; `-k` still imports the whole test file.
- In Windows PowerShell without activating the environment, run tests with `.\.venv\Scripts\python.exe -m pytest -q`.
## Structure

- Target CLI: `python -m activity.train <csv>` cleans rows, builds per-recording windows, evaluates, then refits on all windows and exports Lab 7 JSON. Keep the scaler vectors and coefficient columns in `FEATURES` order.
- Use `GroupKFold` by `subject_id` for scores and out-of-fold predictions, with scaling fitted inside the pipeline. Resample whole subjects' out-of-fold predictions for the confidence interval.

## Rules

- Do not read files in `data/` or send their contents to an AI provider. Use `tests/fixtures/mini_sensor_SYNTHETIC.csv` when sample data is needed.
- Keep `data/` and trained models out of Git; preserve the fixture exception in `.gitignore`.
- Leave `tests/test_pipeline.py`, `tests/test_repo.py`, and fixtures untouched. Add at least two tests beyond the example in `tests/test_own.py`.
- Work on a branch. After CI passes, merge the pull request into `main` with GitHub's **Create a merge commit** option. Do not squash or rebase. Then run `git switch main` followed by `git pull` locally.
