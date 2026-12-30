# The Price of a Pointer (TPOP): reproducibility repository

This repository accompanies the paper **The Price of a Pointer: How Reliably Do Language Models Choose Whom to Ask?** It contains the prompt templates, experiment protocols, preregistration/result reports, modified planner/evaluation code, probe definitions, run inventory, and per-task analysis data for the experiments reported in the paper. Model weights, proprietary API keys, and raw provider request logs are **not** included.

## 1. Repository layout

| Path | Contents |
|---|---|
| `code/` | Core modified files used by the scope-first planner, simulator, LLM client, official judge, and runner/scoring scripts. |
| `code/prompts/` | Verbatim colleague simulator instruction (`default_spider.md`) and three-shot official Match judge checklist (`llm_checklist.md`, `llm_checklist_examples.md`); full routing/final/conflict templates are also in `analysis/planner_prompts_and_run_status_20261224.md`. |
| `analysis/` | Complete protocols + result reports, probe JSON files, audit files, analysis scripts, O/E2E/hit-transition analyses, and reproducibility appendix. |
| `scripts/` | `recompute_table2_sr.py`, `recompute_table15_lsasr.py`, `audit_o_actions.py`; archive-only recomputation from `data/*.csv` (no models/API calls). |
| `logs/` | Arm/metric inventory, run-status/prompt notes, scoring logs, operational repairs, exact recomputation outputs. |
| `ARTIFACTS.md` | Map of the paper artifact table to exact repository files. |
| `data/` | Per-task CSV extracts: probe roles, B-P0/SR/BINT/LSA/LSA-SR choices, D outcomes, end-to-end Match (`e2e_match_bint_57.csv`), O-subtype rows (`o_action_rows.csv`), 13 no-h1 tasks, action mapping; see `data/README.md` and `ARTIFACTS.md`. |
| `run_metrics/` | 351 `topk2_*_metrics.json` aggregate metrics for all stored arms (including 16 BINT end-to-end Match files). |
| `paper/` | Current main LaTeX source (`acl2027_main.tex`), style files, figures, old skeleton. |
| `environment/` | `requirements_pip_freeze.txt` (exact local Python environment package versions). |
| `licenses/` | Upstream PeopleJoin code MIT license and data CDLA-Permissive-2.0 license. |

## 2. Models, simulator, and judge

- **Local simulator / primary judge:** `Qwen3.8-27B`, vLLM 0.23.0, TP=2, bfloat16, max model length 32768, `enable_thinking=false`, temperature 0. Model path used locally: `/root/work/worldmodel/data/modelscope/Qwen/Qwen3.8-27B`. No model commit ID was logged; no weights are redistributed.
- **Agent models:** Qwen3.8-27B (local), GLM-5.4 (`glm-5.4`, reasoning effort high for free-choice; low for Tier-1), Qwen4-max (`qwen4-max`, thinking disabled), DeepSeek v4-pro (`deepseek-v4-pro`; the provider rejects `deepseek-v4.1`), Kimi (`kimi-k3.1-pro`, T=0.6, thinking disabled, Exp A only).
- **Judge:** official `InfoSeekingReferenceOverlapChecklist`; prompt `code/prompts/llm_checklist.md` (+ `llm_checklist_examples.md`); scores 0/1/2 parsed by regex and multiplied by 50. Main/C/P0 judge = local Qwen3.8-27B (T=0, max_tokens 2800; C-B6 rescored with 1024 after a 128-token truncation bug). D was rescored uniformly with external Qwen4-max judge (max_tokens 512) after GLM judge quota exhaustion. Historical cross-family check (Llama-3.3-70B) is reported in the paper; weights are not bundled.
- Provider API server snapshots and raw API request/retention logs were not stored; missing metadata is declared in the run inventory rather than reconstructed. API keys are never published; use your own `DEEPSEEK_API_KEY`, `QWEN_API_KEY`, `GLM_API_KEY`, etc.

## 3. Quickstart / reproduction commands

The upstream benchmark is **PeopleJoin-QA** (see `licenses/` and its official repository for data). The planner runs over the official tenant data and selected task indices; see `code/run_planner_tagged.py` and probe JSONs in `analysis/`.

```bash
# Free-choice two-candidate probe (B-P0 / SR / P0 family)
cd peoplejoin/runs/reactive_official   # after installing the upstream PeopleJoin stack
python run_planner_tagged.py --worker 0 --workers 10 --mode topk2 --tag _<tag> \
  --port-base 64000 --base-url <agent_base_url> --model-name <agent_model> \
  --sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:8002/v1 \
  --probe-file ../../../analysis/probe_BP0_SD_FN.json \
  --indices-file ../../../analysis/probe_indices.json --free --max-contacts 2
```

Environment variables for the free-choice probe: `PEOPLEJOIN_FREE_NEUTRAL=1`, `PEOPLEJOIN_FORCE_H1=1`, `PEOPLEJOIN_FREE_KEEP_QUEUE=1`. For D, use `--inject-only`; for Experiment C-search use `--mask`; for C budget caps use `--max-contacts 2|6`. Exact checker/route prompts and per-experiment commands are in `analysis/planner_prompts_and_run_status_20261224.md`.

Scoring:

```bash
python score_parallel.py --inputs <outputs_dir> --base-url <judge_url> \
  --judge-model <judge_model> --shards 4 --out <metrics.json> --tag <tag>
```

No judge is used for conflict-choice outcomes (B/B-P0/C/P0/D/SR); the outcome is the next-contact action (F/N/STOP) or official Match for D/C.

## 4. Experiment inventory (all reported arms complete; see details in the exported md)

| Group | Arms / choices | Main artifact |
|---|---|---|
| Main 500-task evaluation | 17 arms ×500 | `paper/acl2027_main.tex` Tables; `run_metrics/` |
| Redirection 100 audit | 4 arms ×100; 43 tenants | `analysis/审计_20261221_数据对齐与复现.md`; `analysis/redirection_100_alignment.json` |
| Calibration refusal | 32 arms / 1,824 traces | `analysis/校准拒绝实验_协议_20261221.md` / `_结果_` |
| Experiment A (semantic vs salience) | core 40 + option 8 + G-ctrl 12 + A2/A4 12 | `analysis/实验A_结果_20261222.md`; `probe_expA_*` |
| Experiment B / B-P0 (Swap-and-Repeat) | 456 / 456 choices | `analysis/实验B_结果_20261222.md`, `实验B_P0*` |
| GLM same-order repeat | 228 choices | `analysis/实验B_P0_同序重复_结果_20261222.md` |
| DeepSeek v4-pro two runs | 456 choices | `analysis/实验B_P0_DeepSeek_v4pro_20261223.md` |
| Qwen3.8 repeat + Qwen4 first/repeat | 228 + 456 choices | `analysis/实验B_P0_Qwen重复_20261225.md` |
| Experiment C (two-world costs; Qwen4; B=6) | 456+228; C-B6 456 | `analysis/实验C_结果_20261222.md` |
| P0 near-threshold grid | 27 arms ×57=1,539 choices | `analysis/实验P0_近阈值网格_结果_20261222.md` |
| P0e end-to-end budget/alt quality | 16 arms×22 test=352 choices; C-B6 8×57 | `analysis/实验P0e_端到端预算备选_结果_20261222.md` |
| Experiment D independent budget | 18 arms×100=1,800 trajectories | `analysis/实验D独立复现_结果_20261222.md`; `data/d_outcomes_100.csv` |
| E2E Match on BINT trajectories | 16 arms×57=912 judged | `analysis/实验E2E_Match_结果_20261229.md`; `data/e2e_match_bint_57.csv` |
| BINT interleaved order×round control (GLM/DeepSeek) | 2 models×4×2×57=912 choices | `analysis/实验BINT交错换序批次_结果_20261228.md`; `data/bint_choices_57.csv` |
| LSA-SR symmetric-template swap+repeat (GLM/DeepSeek) | 2 models×8×2×57=1,824 choices | `analysis/实验LSASR_对称模板换序重复_结果_20261228.md`; `data/lsasr_choices_57.csv` |
| LSA language-symmetric assertion control | 2 models×8×57=912 choices | `analysis/实验LSA语言对称断言_结果_20261227.md`; `data/lsa_choices_57.csv` |
| SR independent Swap-and-Repeat (100 new tasks) | GLM/DeepSeek 1,600 + Qwen4 800 + Qwen3.8 800 =3,200 choices | `analysis/实验SR独立换序复现_协议_20261225.md` / `_结果_`; `data/sr_choices_100.csv` |

### Key findings reproduced in this package

- **Coverage substitution**: on 100 redirection tasks, newly covered tasks (55/100) show a direct measured pointer-effect drop of +54.55 pp [37.50,68.25] (43-tenant cluster bootstrap); coverage-lost is 0 (nested lists).
- **Swap-and-Repeat**: on the original 57-task template, raw cross-order disagreement ranks GLM above DeepSeek (23.68% vs 21.93%; diff −1.75 pp [−11.90,+7.07]) while repeat-adjusted Excess reverses the sample ranking (GLM 2.63% vs DeepSeek 14.47%; Δ +11.84 pp [+0.51,+21.25]). The 100 new-organization sample reproduces the sample point-estimate reversal (raw −4.00 pp [−9.25,+1.50]; Excess Δ +13.25 pp [+8.08,+18.62]).
- **Gap persistence on controls**: BINT interleaved original-template control (912 choices; all arms same window) gives Δ_Excess +17.11 pp [+9.32,+26.67]; LSA-SR symmetric-template control (1,824 choices) gives raw Δ +7.46 [0.00,+14.88] and corrected Δ +18.20 [+9.62,+26.60] — same-direction gap, **not** an additional reversal. Template difference-of-differences (same 57 tasks, identity D) is +2.19 pp [−17.62,+17.06] (null). The DS−SD interaction is +34.65/+28.95/+26.50 pp on LSA-SR/BINT/new-100, all significant.
- **O-class audit**: O is not pure STOP. SR-100 O=459/3,200 = 416 no_h1_reply +15 stop_after_h1 +22 other_contact +6 no_contact; the same 13 tasks (3 Unanswerable) lack first-hop replies across all models/runs/conditions. All O miss the true holder; 87-task valid subset Δ_Excess=+15.23 pp [+9.66,+20.65]. Qwen3.8-27B: original 456/456 F; new org 688/800 F +0 N +112 O (not "always F"). Direct F↔N contribution: new-100 +11.75 pp [7.04,16.91]; LSA-SR DS +33.77 pp [17.54,49.11].
- **End-to-end Match (BINT 912 trajectories, official Qwen3.8-27B judge, 0 skipped)**: GLM mean Match 40.46; Swap absolute change 7.02 [4.17,10.51] vs Repeat 8.11 [5.04,11.68] (diff −1.10 [−2.04,−0.26]); signed Swap +3.29 [0.46,6.50] (no net loss). DeepSeek mean 35.42; Swap absolute 7.89 [3.72,11.70] vs Repeat 3.29 [0.99,6.13] (diff +4.61 [1.32,7.45]); signed Swap −4.61 [−8.00,−0.71], driven by DS (−10.96 points; degrade 12.7% vs improve 0.9%).
- **Experiment D (1,800 trajectories, 100 new tasks)**: the post-hoc 99-task budget reversal did **not** replicate across three models (q27 $I=-0.50$ [−5.15,+4.80]; GLM $I=-5.00$ [−12.11,+1.52]; Qwen4 $I=+3.75$ [+0.74,+6.93], opposite sign); reported as null/opposite, not pooled with the 99-task analysis.


## 4. Two reproduction modes (archive vs re-running)

- **Archive recomputation (no model/API calls):** `python3 scripts/recompute_table2_sr.py` (Table 2) and `python3 scripts/recompute_table15_lsasr.py` (Table 15 stratified/interaction); choice mapping rules in `data/CHOICE_MAPPING.md`; reads `data/b_p0_choices_57.csv`, `data/sr_choices_100.csv` (2,400 rows, 3 hosted API models) and `data/sr_choices_100_qwen38.csv` (800 rows, local Qwen3.8-27B) and reproduces Table 2 (Swap/Repeat/Excess), joint-bootstrap CIs, and raw-swap-difference CIs. `data/lsa_choices_57.csv` (912 rows) reproduces the LSA follow-rate tables. No endpoints, keys, weights, or judge calls are needed for these checks.
- **Re-running agents/judges (requires models/services):** use `code/` + `analysis/` probes and `run_planner_tagged.py` / `score_parallel.py` with your own local Qwen3.8-27B vLLM simulator and API credentials/provider configurations. Provider server snapshots and raw API logs were not stored; model names, prompts, decoding settings, and service windows are documented but cannot guarantee identical remote responses.

## 5. Data schemas

See `data/README.md`. All CSVs are derived only from saved outputs; no synthetic values were invented. The B-P0/SR/BINT choice coding uses F = speaker-recommended (wrong colleague), N = directory-recommended (target colleague), O = aggregate other (no_h1_reply / stop_after_h1 / other_contact / no_contact). See `data/CHOICE_MAPPING.md` and `data/o_action_rows.csv`. D includes official Match and exposure (`exposed_ge1_contact`) per task/arm.

## 6. Known limitations and operational notes

- Simulators are local vLLM servers; 8003 was restarted after an outage and affected empty arms were deleted/re-run. All final arms were validated for complete/non-empty outputs (57/57, 100/100, 22/22 as applicable).
- GLM judge quota exhausted during D scoring; all D outcomes were uniformly rescored with Qwen4-max judge. C-B6 initial 128-token judge truncation was corrected by rescoring with 1024 tokens. These are documented in the run inventory.
- 16/100 D/SR independent tasks have Unanswerable reference responses and are retained in primary analyses; 84-task answerable-subset summaries are reported in result files. Separately, 13 tasks lack a first-hop reply in SR (3 of them Unanswerable); all 100 tasks are retained in the primary denominator and the valid-87 subset is reported.
- The independent 100-task SR set contains one duplicate-question pair (`csu_1_42`, `csu_1_36`); probe roles were canonicalized before running (documented in `analysis/实验SR独立换序复现_协议_20261225.md`) and all 100 tasks retained.
- Provider model snapshots, API raw logs, provider retention terms, and model weight commit IDs were not recorded; do not treat missing metadata as reconstructed. Local model weights are not included.

## 7. Citation

If you use this artifact, please cite the paper *The Price of a Pointer: How Reliably Do Language Models Choose Whom to Ask?* and the PeopleJoin-QA benchmark. License terms for upstream code/data are in `licenses/`.
