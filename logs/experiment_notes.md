# Operational notes / repairs (2025-12 to 2026-12-30)

- Local Qwen3.8-27B vLLM servers (ports 8002/8003/8004) were restarted after transient outages; affected arms were re-run and verified to have 57/57 or 100/100 valid outputs.
- One disk-full event caused truncated JSON in GLM C-B6 C2-follow and GLM P0e p050 arms; those arms were repaired and rechecked.
- GLM judge API quota was exhausted during D scoring; all D arms were uniformly rescored with Qwen4-max judge (max_tokens=512). C-B6 was rescored with local Qwen3.8-27B at max_tokens=1024 after a 128-token truncation issue.
- P0 grid p031/p050/p073 had incomplete arms repaired; P0e GLM p050 repaired; all final arms checked for complete outputs.
- SR independent 100 tasks: one duplicate-question pair (`csu_1_42`, `csu_1_36`) was canonicalized before running and both tasks retained.
- O-class audit revealed 13 tasks with no first-hop reply across all models/runs/conditions; 13 no_h1 tasks (3 Unanswerable) are documented in `data/no_h1_tasks.csv`. All O trajectories missed the true holder; stop-after-h1 vs parser fallback cannot be separated because planner action/backend logs were not retained.
- BINT interleaved control initially failed because stale hypercorn backends occupied ports 60200-60360; stale processes were cleared and the 16 arms rerun successfully (all 57/57).
- All model weights and API keys are excluded from the repository.
