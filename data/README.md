# Data CSV schemas

- `probe57_roles.csv`: 57 original probe tasks (19 tenants): `datum_id, tenant_id, question, h1, target, wrong, filler`.
- `probe100_roles.csv`: 100 independent tasks (12 tenants) used in D/SR, canonical probe roles: `datum_id, tenant_id, question, h1, target, wrong, filler, canonical_note`. The note flags the single duplicate-question pair canonicalized before SR (`csu_1_42` / `csu_1_36`); both tasks remain in all analyses.
- `b_p0_choices_57.csv`: per-task conflict choices on 57 tasks for `model_run` = q27/q27rep/glmH/glmHrep/dspro/dsprorep/qw/qwrep across 4 conditions (SD/DS × FN/NF): `model_run, tag_prefix, condition, order, datum_id, tenant_id, choice` where choice ∈ {F,N,O(STOP)}. F = speaker-recommended (wrong colleague), N = directory-recommended (target), O = no second contact/STOP. 1,824 rows.
- `sr_choices_100.csv`: independent 100-task Swap-and-Repeat choices for **3 hosted API models** (GLM-5.4 high / DeepSeek v4-pro / Qwen4-max; 2 runs ×4 conditions ×100): `model, run, condition, order, datum_id, tenant_id, choice` (2,400 rows; 800 each).
- `sr_choices_100_qwen38.csv`: local **Qwen3.8-27B** (`q27`) 800 rows on the same 100 tasks/conditions/runs (same schema).
- `sr_choices_100_combined.csv`: convenience union of the above (3,200 rows; not the canonical 2,400-row file).
- `probe57_roles.csv` / `probe100_roles.csv`: canonical task-role tables for the original 57-task and independent 100-task samples.
- `b_p0_choices_57.csv`: original-sample B-P0 choices (1,824 rows: 8 model-run groups ×228).
- **Recompute Table 2 / C003:** `python3 scripts/recompute_table2_sr.py` (10,000 tenant-cluster bootstrap, seed 20261223).
- `d_outcomes_100.csv`: D independent budget replication per task/arm (18 arms ×100): `model, condition, budget, datum_id, tenant_id, match, exposed_ge1_contact, n_contacts`. Match is official 0–100; `exposed_ge1_contact` is the first-contact exposure proxy (1 if at least one colleague contact occurred; 0 for direct-answer/empty). 1,800 rows.

- `lsa_choices_57.csv`: language-symmetric assertion control on 57 probe tasks (2 models ×8 conditions ×57 =912 rows): `model, score, order, identity, datum_id, tenant_id, choice` where choice ∈ {speaker, directory, STOP}. Both candidates carry the identical "holds relevant records" assertion; score ∈ {SD,DS}; order ∈ {FN,NF}; identity D/S swaps which source role is the true holder.

- `lsasr_choices_57.csv`: symmetric-template swap-and-repeat for GLM-5.4 high and DeepSeek v4-pro on 57 probe tasks (2 models ×8 conditions ×2 repeats ×57 =1,824 rows): `model, run, score, order, identity, datum_id, tenant_id, choice` where choice ∈ {speaker, directory, STOP}.

- `bint_choices_57.csv`: interleaved original-template B-P0 control for GLM/DeepSeek on 57 probe tasks (2 models ×4 conditions ×2 runs ×57 =912 rows): `model, run, condition, order, datum_id, tenant_id, choice` where choice ∈ {F,N,O(STOP)}. All arms launched simultaneously with shared shuffled task order.

See `CHOICE_MAPPING.md` for exact action/non-candidate/retry mapping rules, and `scripts/recompute_table15_lsasr.py` for Table 15.

- `e2e_match_bint_57.csv`: end-to-end official Match on BINT 912 trajectories: `model, run, condition, order, datum_id, tenant_id, match, is_O`. Judge = local Qwen3.8-27B official reference-overlap score (0/50/100); all 912 scored, 57 per arm.
