# Logs and run-status notes

- `arm_metrics_inventory.csv`: compact inventory of all 351 metric JSONs in `run_metrics/` (tag, judged count, skipped count, mean Match, raw entries).
- `run_status_and_prompts.md`: full prompt templates, decoding/judge settings, per-experiment arm inventory, and repair/status notes (also in `analysis/`).
- `scoreBINT_group{0,1,2}.log`: official Qwen3.8-27B judge scoring logs for the 16 BINT arms (912 trajectories; every arm 57/57, skipped=0).
- `experiment_notes.md`: operational anomalies and repairs.
- Full raw per-task dialogue/backend logs and run output directories are not stored in this lightweight repository (size, privacy); the released per-task CSVs (`data/`), metrics (`run_metrics/`), probes (`analysis/`), protocols/reports (`analysis/`), and scoring scripts fully specify the analyses. Provider-side request logs, model snapshots, and API keys are not available and are not reconstructed.
