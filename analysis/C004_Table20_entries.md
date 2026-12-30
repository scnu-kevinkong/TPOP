# C004 / Table 20 补充包文件清单与复算入口（2026-12-27）

## 结论核对
- 实际补充包 `sr_choices_100.csv` 的 2,400 行 = **3 个托管 API 模型**，每个 800 行：
  - GLM-5.4 high (`glmH`) 800 行（4 条件 SD/DS×FN/NF ×2 轮×100 题）
  - DeepSeek v4-pro (`dspro`) 800 行
  - Qwen4-max (`qw`) 800 行
- 本地 Qwen3.8-27B 的 800 条新组织决策在 **`sr_choices_100_qwen38.csv`**（`q27`，800 行）；合并便利文件 `sr_choices_100_combined.csv`（3,200 行）也可用，但主表以拆分文件为准。
- `b_p0_choices_57.csv`（1,824 行）= 57 题原始样本的 4 模型×2 轮：`q27/q27rep/glmH/glmHrep/dspro/dsprorep/qw/qwrep` 各 228 行；其中首轮+重复共 8 组，用于原始样本 Table 2 与 C003。
- 复算 Table 2 的脚本：**`scripts/recompute_table2_sr.py`**（读取 `data/b_p0_choices_57.csv`、`data/sr_choices_100.csv`、`data/sr_choices_100_qwen38.csv`；输出每模型 Swap/Repeat/Excess、Excess 95% CI、原始 Swap diff CI；10,000 tenant-cluster bootstrap, seed 20261223）。

## 建议填入 Table 20 的条目（按包内相对路径）
| Supplement file | Models / contents | Rows | Role | Recompute script |
|---|---|---:|---|---|
| `data/sr_choices_100.csv` | GLM-5.4 high 800; DeepSeek v4-pro 800; Qwen4-max 800 | 2,400 | New organizations Table 2 (3 hosted API models) | `scripts/recompute_table2_sr.py` |
| `data/sr_choices_100_qwen38.csv` | Qwen3.8-27B (local, `q27`) 800 | 800 | New organizations Table 2 (Qwen3.8 row) | `scripts/recompute_table2_sr.py` |
| `data/b_p0_choices_57.csv` | Qwen3.8/GLM/DeepSeek/Qwen4 ×2 runs, 228 each (8 model-run groups) | 1,824 | Original sample Table 2 + C003 raw-swap difference | `scripts/recompute_table2_sr.py` |
| `data/sr_choices_100_combined.csv` | all 4 SR models combined (convenience only) | 3,200 | optional combined convenience | `scripts/recompute_table2_sr.py` |

复算命令：`python3 scripts/recompute_table2_sr.py`（在 TPOP repo 根目录；可加 `--data-dir data --reps 10000 --seed 20261223`）。

## C003 原始 Swap 差（同一联合组织重采样脚本输出，10k, seed 20261223）
- 原样本 57 题/19 tenant：DeepSeek − GLM 原始 Swap 差 = **−1.75 pp**，95% CI **[−11.90,+7.07]**（跨零）。
- 新组织 100 题/12 tenant：DeepSeek − GLM 原始 Swap 差 = **−4.00 pp**，95% CI **[−9.25,+1.50]**（跨零）。
- 对比：原始 Swap 率表面上 GLM 更高（原 23.68 vs 21.93；新 21.50 vs 17.50），但差值 CI 均跨零；扣除同序重复后 Excess 排序反转（新样本 Δexp = +13.25 pp [+8.08,+18.62]；原样本扩展 Δ = +11.84 pp [+0.50,+21.23]）。因此原始换序率差不能作为模型排序的显著证据，重复基线校正后的 Excess 才是稳健对比。
- 建议第 6.1/Table 2 句：`Raw cross-order rates suggest GLM is more order-sensitive (DeepSeek−GLM: −1.75 pp [−11.90,+7.07] on the original 57 tasks; −4.00 pp [−9.25,+1.50] on the 100 new tasks), but both raw differences are indistinguishable from zero; after removing same-order repeat disagreement, the excess-instability ranking reverses in favour of DeepSeek (new-sample Δ_exp = +13.25 pp [+8.08,+18.62]).`
