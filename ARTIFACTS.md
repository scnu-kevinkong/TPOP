# Supplementary reproducibility bundle: artifact map

This file maps the paper's artifact table (`tab:repro_artifacts`) to the files in this repository. All per-task CSVs, probe definitions, modified code, and metrics are included; model weights, API keys, raw provider logs, and raw per-task dialogue trees are not redistributed.

| Artifact directory / scope | Key files | Verification and reproduction scope |
|---|---|---|
| `code/` | `planner_orchestrator.py`, `run_planner_tagged.py`, `score_parallel.py`, `simulated_user.py`, `eval.py`, `eval_impls.py`, `llm_client_service.py`, `build_D_independent.py`, `build_planner_configs.py` | Full modified scope-first planner, free-choice/injection switches, simulator client, and parallel official checklist scorer |
| `code/prompts/` | `default_spider.md`, `llm_checklist.md`, `llm_checklist_examples.md` | Verbatim colleague simulator instructions and three-shot official Match judge checklist |
| `data/` | `probe57_roles.csv`, `probe100_roles.csv`, `b_p0_choices_57.csv` (1,824), `bint_choices_57.csv` (912), `sr_choices_100.csv` (2,400), `sr_choices_100_qwen38.csv` (800), `sr_choices_100_combined.csv` (3,200), `lsa_choices_57.csv` (912), `lsasr_choices_57.csv` (1,824), `d_outcomes_100.csv` (1,800), `e2e_match_bint_57.csv` (912), `o_action_rows.csv` (517 O rows), `no_h1_tasks.csv` (13), `o_action_audit.json`, `CHOICE_MAPPING.md` | Canonical probe roles (flagging `csu_1_42`/`csu_1_36`); original 57-task choices (4 models × 2 runs, 228 each); time-interleaved 57-task control (912); new-org Table 2 choices split across 3 hosted API models (800 each: `glmH`, `dspro`, `qw`) and local Qwen3.8-27B (`q27`, 800), plus optional combined file; symmetric-assertion Qwen (912) and GLM/DeepSeek (1,824) choices; budget outcomes; end-to-end Match on BINT trajectories; O-subtype and no-h1 audit; action-mapping specification |
| `scripts/` | `recompute_table2_sr.py`, `recompute_table15_lsasr.py`, `audit_o_actions.py` | Recomputes Tables 2/15-style order, E2E-independent order metrics (all-pairs and direct-swap excess), Directory-minus-Speaker conflict interactions, drift lower bounds, non-O hit–miss transitions, valid-87 subset, and the 13 no_h1_reply audit from `data/*.csv`; 10,000 org-clustered bootstrap draws, seed 20261223; output logs in `logs/` |
| `run_metrics/` | **351** `topk2_*_metrics.json` files | Complete arm-level aggregate metrics across width sweeps, controlled probes, payoffs, budget studies, plus 16 BINT end-to-end Match metrics |
| `logs/` | `arm_metrics_inventory.csv`, `run_status_and_prompts.md`, `experiment_notes.md`, `scoreBINT_group*.log`, `recompute_table2_output.txt`, `recompute_table15_output.txt` | Compact per-arm metric inventory, prompt/run-status notes, scoring logs, operational repairs, and exact recomputation outputs |
| `analysis/` | Preregistered protocols, probe JSONs, audit logs, analysis scripts, bootstrap outputs | Exact probe definitions, alignment audits, O/E2E/hit-transition reports, and scripts recomputing all empirical CIs and figures |
| `environment/` & `licenses/` | `requirements_pip_freeze.txt`, PeopleJoin MIT and CDLA-Permissive-2.0 licenses | Exact local Python package versions and upstream benchmark code/data license terms |
| `paper/` | `acl2027_main.tex`, `acl.sty`, figures, references | Current manuscript source and appendix tables |

## Quick archive-only verification (no API/model calls)

```bash
python3 scripts/recompute_table2_sr.py      # org-bootstrap outputs saved in logs/recompute_table2_output.txt
python3 scripts/recompute_table15_lsasr.py  # outputs saved in logs/recompute_table15_output.txt
python3 scripts/audit_o_actions.py
```

The scripts read only `data/*.csv` and use 10,000 organization-cluster bootstrap draws (seed 20261223). Re-running agents/judges additionally requires local Qwen3.8-27B vLLM servers, the PeopleJoin-QA tenant data, and the relevant API credentials/provider configurations; raw provider request logs and model snapshots were not stored. See `README.md` for both reproduction modes.
