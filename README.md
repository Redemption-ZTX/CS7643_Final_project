# CS 4644/7643 — Final project: multilingual human-preference prediction

**Aligning Multilingual LLM Responses with Human Preferences**

## Data (required)

- Put the Kaggle WSDM competition `train.parquet` and `test.parquet` under [`data/`](data/).
- The pipeline in [`code/`](code/) reads that copy and writes prepared splits to `code/artifacts/data/`.

## Code

See [`code/README.md`](code/README.md) for install, `prepare.py`, baselines, QLoRA teacher, KD student, and evaluation.

## GitHub

To push this tree to a new GitHub repository, follow [`GITHUB.md`](GITHUB.md). Large data and `code/artifacts/` are gitignored.

## Report

- Draft: [`report/final_report.md`](report/final_report.md)
- ICLR LaTeX (if present): `report/latex/`
