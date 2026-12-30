#!/usr/bin/env python3
"""Parallel official evaluation without the DPC-hostile symlink sharding.

eval_shards.py builds shard dirs with symlinks and rmtree; on this DPC mount
that leaves busy files and fails on re-runs.  This variant:

  * creates a fresh timestamped root per call,
  * hard-links datums into shard dirs instead of symlinking,
  * launches the official run_evals.py per shard,
  * merges with eval_shards.merge (same weighting).

Usage:
  python3 score_parallel.py --inputs <abs dir> --base-url http://127.0.0.1:8000/v1 \
      --shards 4 --out <abs metrics.json> --tag topk2full
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
REPO = Path("/root/work/ICML2027/peoplejoin/peoplejoin")
PYTHON = "/root/work/ICML2027/hiddenbench_env/bin/python"

sys.path.insert(0, str(RUN))
from eval_shards import merge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge-model", default="Qwen3.8-27B")
    args = ap.parse_args()

    inputs = Path(args.inputs).resolve()
    files = sorted(inputs.glob("*.datum.json"))
    if not files:
        raise SystemExit(f"no datums under {inputs}")

    root = RUN / "logs" / f"score_{args.tag}_{int(time.time())}"
    root.mkdir(parents=True, exist_ok=False)
    procs = []
    for shard in range(args.shards):
        folder = root / f"shard{shard}"
        folder.mkdir()
        for path in files[shard :: args.shards]:
            os.link(path, folder / path.name)
        env = os.environ.copy()
        env.update(
            {
                "PYTHONPATH": ".:src",
                "PATH": "/root/work/ICML2027/hiddenbench_env/bin:" + env.get("PATH", ""),
                "NLTK_DATA": "/root/work/ICML2027/nltk_data",
                "PEOPLEJOIN_BASE_URL": args.base_url,
                "PEOPLEJOIN_API_KEY": os.environ.get("JUDGE_API_KEY", "EMPTY"),
                "PEOPLEJOIN_MODEL": args.judge_model,
                "PEOPLEJOIN_LOG_DIR": str(root / f"shard{shard}" / "logs"),
                "PEOPLEJOIN_CALL_LOG": str(root / f"shard{shard}" / "calls.jsonl"),
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
        )
        out = root / f"shard{shard}" / "metrics.json"
        log = (root / f"shard{shard}" / "console.log").open("w")
        procs.append(
            (
                subprocess.Popen(
                    [
                        PYTHON,
                        str(REPO / "src/experimentation/run_evals.py"),
                        "--saved_outputs_folder",
                        str(folder),
                        "--metrics_file",
                        str(out),
                        "--metric_names",
                        "task_efficiency",
                        "reference_overlap_using_llm",
                        "people_contacted",
                        "--cache_file_name",
                        str(root / f"shard{shard}" / "cache.txt"),
                    ],
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                out,
                log,
            )
        )
    parts = []
    for proc, out, log in procs:
        rc = proc.wait()
        log.close()
        if rc != 0 or not out.exists():
            raise SystemExit(f"shard failed rc={rc} out={out}")
        parts.append(json.loads(out.read_text()))
    merged = merge(parts)
    Path(args.out).write_text(json.dumps(merged, indent=2))
    print(
        json.dumps(
            {
                "tag": args.tag,
                "tasks": len(files),
                "match": merged["reference_overlap_using_llm"]["reference_overlap_using_llm"],
                "count": merged["reference_overlap_using_llm"]["reference_overlap_using_llm_count"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
