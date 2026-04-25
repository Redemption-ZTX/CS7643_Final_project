# WSDM Cup — Multilingual Chatbot Arena (local copy)

Place the official release files here before running `code/data/prepare.py`:

- `train.parquet` — public training split (from the course or project data release)
- `test.parquet` — held-out test split (only `id` + `prompt` + candidates for inference; labels not used in our training split)

These are **not** committed to git (see root `.gitignore`).

To verify files are present (or copy from another folder on disk):

```bash
cd code
python data/download.py --out ../data
# optional: python data/download.py --out ../data --source /path/to/folder
```
