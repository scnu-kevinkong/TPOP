# 修正：Qwen3.8-27B 的 F 统计分母与 Table newruns 行（2026-12-29）

## 问题
第 6.3 节原句“Qwen3.8-27B 在两个样本中每次都选择 F”与附录 G.6/Table newruns 不一致：新组织 100 题×4 条件×2 轮共 800 条记录中有 112 条 O（非候选人/未联系），不能把这 112 条算作 F，也不能用“每次”覆盖全部 800 条。

## 精确统计
| Sample / denominator | F | N | O | 说明 |
|---|---:|---:|---:|---|
| 原样本 57 题×4 条件×2 轮 = **456** | **456/456 (100.0%)** | 0 | 0 | Qwen3.8 两轮、四条件全 F；无 O |
| 新组织 100 题×4 条件×2 轮 = **800** | **688/800 (86.0%)** | **0** | **112/800 (14.0%)** | 每条件每轮 86 F + 13 no_h1 + 1 other = 100 |
| 新组织，非 O（F/N）分母 = **688** | **688/688 (100.0%)** | 0 | — | 只有在“已选角色候选”的条件下才是全 F |
| 新组织，仅首轮 = **400** | 344/400 (86.0%) | 0 | 56/400 (14.0%) | 两轮相同 |

- 新组织 112 O = **104 no_h1_reply**（13 道固定题×4 条件×2 轮，跨模型一致；3 道 Unanswerable（bike_1_68、bike_1_84、college_2_155）、10 道可回答）+ **8 other_contact**（每条件/轮 1 次），**无 post-h1 stop**；全部 O 均未接触真实 target；这 112 条不能称为 STOP。
- 因此准确表述是：**Qwen3.8-27B 从不选择 N；原样本 456/456 F；新组织 688/800 F（86.0%），另有 112/800 O，不是每次 F。条件于选择候选人（非 O）时，688/688 全 F。**

## Table newruns（补充 Qwen3.8-27B 行）
列含义沿用 Table newruns：Order 列为每 100 题的 F 计数；higher-rated 列中 speaker higher 时 higher source=F，directory higher 时 higher source=N；O 为两轮合计。

| Agent | Run | Speaker higher F first | Speaker higher N first | Directory higher F first | Directory higher N first | Per choice (higher rating) | All four | All eight | O (both runs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 1 | 86 | 86 | 86 | 86 | **172/400** | 0 | 0 | **112** |
|  | 2 | 86 | 86 | 86 | 86 | **172/400** | 0 |  |  |

（表末 O 112 为两轮合计；按轮为 56/400。若表按模型只列两行示例，可在 Qwen3.8 行后加脚注：O=104 no_h1+8 other，无 N、无 post-h1 stop。）

## 建议替换 §6.3 原句
> Qwen3.8-27B never chooses the directory candidate N in either sample. On the original 57-task sample it chooses F in 456/456 choices (four conditions × two runs; 0 O). On the 100 new-organization tasks, 688/800 choices are F (86.0% in every condition and both runs), 0 are N, and 112/800 are O (14.0%: 104 no_h1_reply + 8 other_contact; no post-h1 stop). Conditional on choosing one of the two role candidates (non-O), it chooses F in 688/688 cases; the unconditional F rate is 86.0%, not 100%.
