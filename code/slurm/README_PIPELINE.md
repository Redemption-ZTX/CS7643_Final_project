# 一键跑通全程（prepare → H1 → teacher → soft labels → student → eval → 出图）

脚本：[`run_full_pipeline_h200.sh`](run_full_pipeline_h200.sh)

## 必须在 GPU 计算节点上启动

在 `salloc` 成功后，Slurm 会把你的 shell 放到计算节点（例如 `atl1-1-03-013-19-0`）。**请在该提示符下**执行，不要只在登录节点上试。

```bash
cd /home/hice1/tzhao353/final_project/code
export TRAIN_SUBSET=30000    # 默认与旧脚本一致；全量数据用:  export FULL_RUN=1
bash slurm/run_full_pipeline_h200.sh
```

日志（含 tee 到终端）：`~/scratch/final_project_pipeline_logs/pipeline_*.log`  
可用另一窗口：`tail -f ~/scratch/final_project_pipeline_logs/pipeline_*.log`

## 常见错误：在已有 allocation 里再 `srun --gres=gpu:1`

会和当前交互任务争用 GPU，子任务可能**一直等待**。若必须从**登录节点**往已有 job 里塞一步，请用：

```bash
srun --jobid=<你的JOBID> --overlap --ntasks=1 --cpus-per-task=16 \
  bash -lc 'cd /home/hice1/tzhao353/final_project/code && TRAIN_SUBSET=30000 bash slurm/run_full_pipeline_h200.sh'
```

**不要**再加 `--gres=gpu:...`（除非清楚集群多步并发规则）。

## 环境变量（可选）

| 变量 | 含义 |
|------|------|
| `TRAIN_SUBSET=30000` | teacher / student / train 上 soft label 都用前 N 行（默认 30000） |
| `FULL_RUN=1` | 不用 subset，全量训练（非常久） |
| `SKIP_BASELINE=1` | 跳过 H1（已有 `artifacts/baseline` 时） |

## 数据路径

仅使用官方数据：`/home/hice1/tzhao353/final_project/data/train.parquet`（由 `prepare.py` 写入 `artifacts/data/`）。
