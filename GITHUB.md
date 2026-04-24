# Push this project to GitHub

Large files are **not** committed (see `.gitignore`): Kaggle `train.parquet` / `test.parquet`, and everything under `code/artifacts/` (checkpoints, `.npy`, etc.). Clone the repo and follow `code/README.md` to reproduce.

## One-time: create an empty repo on GitHub

1. Open https://github.com/new  
2. Repository name: e.g. `cs4644-wsdm-preference`  
3. **Do not** add README / .gitignore / license (this folder already has them).  
4. Create repository.

## Push from this machine

```bash
cd /home/hice1/tzhao353/final_project
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Use SSH if you prefer:

```bash
git remote add origin git@github.com:YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If GitHub asks for auth, use a **Personal Access Token** (HTTPS) or your SSH key.

## Optional: upload Kaggle data elsewhere

If you want collaborators to get data without Kaggle, use a release asset, Google Drive link, or institutional storage — do not commit parquet to git.
