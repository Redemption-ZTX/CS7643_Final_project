# Push this project to GitHub

Large files are **not** committed (see `.gitignore`): `train.parquet` / `test.parquet` under `data/`, and everything under `code/artifacts/` (checkpoints, `.npy`, etc.). Clone the repo and follow `code/README.md` to reproduce.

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

## PACE / remote SSH: `Missing or invalid credentials` and `ENOENT ... vscode-git-...sock`

On compute nodes, Git may be configured to use **Cursor/VS Code’s** credential helper. That opens a local socket that **does not exist** in a plain SSH session, so `git push` fails with `connect ENOENT`.

**1. Use a working credential method on the cluster**

- **SSH (recommended on HPC):** Add a public key to [GitHub SSH keys](https://github.com/settings/keys), then:

  ```bash
  cd /home/hice1/tzhao353/final_project
  git remote set-url origin git@github.com:Redemption-ZTX/CS7643_Final_project.git
  git push -u origin main
  ```

- **HTTPS + Personal Access Token:** Create a [fine-grained or classic token](https://github.com/settings/tokens) with `Contents: Read and write` for the repo. Then either:
  - Run `git push` and when prompted, use your **GitHub username** and the **token** as the password, after disabling the broken helper (step 2), **or**
  - Push from your **laptop** (clone, add `origin`, push) if you do not want tokens on the cluster.

**2. Stop using the missing VS Code helper (for that repo or globally)**

```bash
# Prefer only this repository (safer on shared systems)
cd /home/hice1/tzhao353/final_project
git config --local credential.helper ""
```

If needed, also clear a global helper that was set to `vscode` / `!f() { /usr/bin/...` (check with `git config --list --show-origin | grep credential`).

**3. If you use HTTPS, remember the token (optional)**

```bash
git config --global credential.helper 'store --file=/home/hice1/tzhao353/.git-credentials'
# Then one successful push; Git stores the URL with embedded credentials, or you edit that file by hand. Protect file permissions: chmod 600 ~/.git-credentials
```

(Prefer **SSH** to avoid keeping tokens in a file on shared storage.)

## Optional: sharing the dataset

If you want collaborators to get the parquets without checking them in, use a release asset, cloud drive link, or institutional storage — do not commit parquet to git.
