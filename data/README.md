# WSDM Cup — Multilingual Chatbot Arena (local copy)

Place the **official** competition files here:

- `train.parquet` — from [Kaggle: wsdm-cup-multilingual-chatbot-arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
- `test.parquet` — same
- `sample_submission.csv` — optional template

All training, baselines, and reports use this directory (or a path symlinked to these files).

Splits and swap-augmented training data are produced by `code/data/prepare.py` into `code/artifacts/data/`; the source of truth is always `train.parquet` in this folder.
