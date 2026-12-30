# 同 57 题模板差异检验（C002 改判条件，2026-12-28）

为回答“若要断言对称模板显著放大效应，需在相同 57 题上直接估计两个模板的模型差之差及配对区间，并说明持有人身份如何对齐”：

- 对齐：同样 57 题/19 tenant、同样 GLM-5.4 high/DeepSeek v4-pro、同样两轮与 SD/DS×FN/NF；两边均取 **identity D**（directory 候选=真实持有者；speaker 候选=wrong），确保持有人身份一致。BINT=交错原模板（无同等断言）；LSA-SR identity D=对称模板（双方同等“持有相关记录”断言）。
- 每模型 Excess 差（DeepSeek−GLM）：BINT **+17.11pp**；LSA-SR identity D **+19.30pp**。
- **模板差之差（LSA 对称 − BINT 交错原模板） = +2.19pp，19-tenant 联合 cluster bootstrap 10k 95% CI [−17.62,+17.06]**（跨零）。
- 对照原分批 B-P0（同样 57 题 identity D）Δ=+11.84pp；LSA−原分批差 = +7.46pp [−11.02,+26.60]（也跨零，且设计非同时/协议不同，仅参照）。
- 结论：不能宣称“对称模板显著放大/缩小”模型差；能说的是**两个模板上 DeepSeek Excess 都高于 GLM**（BINT +17.11 [+9.32,+26.67]；LSA +19.30 identity D，之前全 identity +18.20 [+9.62,+26.60]），且原模板两个样本有 raw→excess 符号反转，对称模板为同向差距（不是反转）。
