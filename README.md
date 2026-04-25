# CS 4644/7643 — Final project: multilingual human-preference prediction

**Aligning Multilingual LLM Responses with Human Preferences**

## Data (required)

- Put the official WSDM Multilingual Chatbot Arena `train.parquet` and `test.parquet` under [`data/`](data/) (see [`data/README.md`](data/README.md)).
- The pipeline in [`code/`](code/) reads that copy and writes prepared splits to `code/artifacts/data/`.

## Code

See [`code/README.md`](code/README.md) for install, `prepare.py`, baselines, QLoRA teacher, KD student, and evaluation.

## GitHub

To push this tree to a new GitHub repository, follow [`GITHUB.md`](GITHUB.md). Large data and `code/artifacts/` are gitignored.

## Report

- Draft: [`report/final_report.md`](report/final_report.md)
- ICLR LaTeX (if present): `report/latex/`
