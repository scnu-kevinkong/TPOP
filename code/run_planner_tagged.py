"""Run independent official PeopleJoin tasks, each with a fresh backend process."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path("/root/work/ICML2027/peoplejoin/peoplejoin")
RUN = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
PYTHON = "/root/work/ICML2027/hiddenbench_env/bin/python"
BACKEND = RUN / "start_backend_planner.sh"
EXP = REPO / "src/experimentation/experiment_with_hitl_or_simulation.py"
MANIFEST = json.loads((RUN / "configs/planner_manifest.json").read_text())
OUT = RUN / "planner_outputs"
DONE = RUN / "logs/planner_done.jsonl"
MODE = "compositional"
MODEL_NAME = "Qwen3.8-27B"
SIM_MODEL = ""
RANDOM_EXPAND = 0.0
PROBE_FILE = ""
INDICES_FILE = ""
SIM_BASE = ""
TAG = ""
PORT_BASE = 8600


def base_env():
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": ".:src",
        "PATH": "/root/work/ICML2027/hiddenbench_env/bin:" + env.get("PATH", ""),
        "NLTK_DATA": "/root/work/ICML2027/nltk_data",
        "PEOPLEJOIN_BASE_URL": os.environ.get("PLANNER_BASE_URL", "http://127.0.0.1:8002/v1"),
        "PEOPLEJOIN_API_KEY": os.environ.get("PLANNER_API_KEY", "EMPTY"),
        "PEOPLEJOIN_MODEL": MODEL_NAME,
        "PEOPLEJOIN_RANDOM_EXPAND": str(RANDOM_EXPAND),
        "PEOPLEJOIN_PROBE_FILE": PROBE_FILE,
        "PEOPLEJOIN_BACKEND_HOST": "127.0.0.1",
        "PEOPLEJOIN_PLANNER_MODE": MODE,
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    })
    return env


def wait_ready(port, proc, timeout=90):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with opener.open(f"http://127.0.0.1:{port}/clear", timeout=5) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def stop_group(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(20):
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def append_done(record):
    line = json.dumps(record, ensure_ascii=False)
    with DONE.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run_one(index, worker, attempt):
    item = MANIFEST[index]
    datum_id = item["datum_id"]
    port = PORT_BASE + worker
    task_dir = RUN / f"logs/planner_{MODE}{TAG}" / f"{index:04d}_{datum_id}" / f"attempt{attempt}"
    backend_dir = task_dir / "backend"
    sim_dir = task_dir / "sim"
    backend_dir.mkdir(parents=True, exist_ok=True)
    sim_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    env = base_env()
    env.update({
        "AGENT_CONF": str(RUN / "planner_agent_configs" / f"agentconf_{item['tenant_id'].split('/')[-1]}_planner.json"),
        "PEOPLEJOIN_BACKEND_PORT": str(port),
        "PEOPLEJOIN_LOG_DIR": str(backend_dir),
        "PEOPLEJOIN_CALL_LOG": str(backend_dir / "calls.jsonl"),
    })
    backend_log = (backend_dir / "console.log").open("w")
    backend = subprocess.Popen([str(BACKEND)], cwd=REPO, env=env,
                               stdout=backend_log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    started = time.time()
    rc, timed_out = None, False
    try:
        if not wait_ready(port, backend):
            return {"index": index, "worker": worker, "attempt": attempt,
                    "datum_id": datum_id, "rc": "backend_failed", "saved": False,
                    "seconds": round(time.time() - started, 1)}
        sim_env = base_env()
        if SIM_MODEL:
            sim_env["PEOPLEJOIN_MODEL"] = SIM_MODEL
        if SIM_BASE:
            sim_env["PEOPLEJOIN_BASE_URL"] = SIM_BASE
        sim_env.update({
            "PEOPLEJOIN_BACKEND_PORT": str(port),
            "PEOPLEJOIN_LOG_DIR": str(sim_dir),
            "PEOPLEJOIN_CALL_LOG": str(sim_dir / "calls.jsonl"),
        })
        with (task_dir / "experiment.log").open("w") as exp_log:
            try:
                completed = subprocess.run(
                    [PYTHON, str(EXP),
                     str(RUN / "planner_exp_configs" / f"experiment_{index}.json"),
                     str(OUT)],
                    cwd=REPO, env=sim_env, stdout=exp_log,
                    stderr=subprocess.STDOUT, timeout=1200,
                )
                rc = completed.returncode
            except subprocess.TimeoutExpired:
                rc, timed_out = "timeout", True
    finally:
        stop_group(backend)
        backend_log.close()
    saved = (OUT / f"{datum_id}.datum.json").is_file()
    return {"index": index, "worker": worker, "attempt": attempt,
            "datum_id": datum_id, "rc": rc, "timed_out": timed_out,
            "saved": saved, "seconds": round(time.time() - started, 1)}


def main():
    global MODE, OUT, DONE
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=500)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--mode", choices=["compositional", "topk", "topk2", "single_step", "bea"],
                        default="compositional")
    parser.add_argument("--tag", default="", help="suffix for output/done paths, e.g. _mask")
    parser.add_argument("--port-base", type=int, default=8600)
    parser.add_argument("--mask", action="store_true", help="strip holder names from replies")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--topk-k", type=int, default=0, help="override top-k for mode=topk")
    parser.add_argument("--ref-style", choices=["", "role", "disjunct"], default="")
    parser.add_argument("--voi-deref", action="store_true")
    parser.add_argument("--clarify", action="store_true")
    parser.add_argument("--cascade", action="store_true")
    parser.add_argument("--ask-ambig", action="store_true")
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--inject-only", action="store_true")
    parser.add_argument("--blind-follow", action="store_true")
    parser.add_argument("--clarify-noinfo", action="store_true")
    parser.add_argument("--alpha0-broaden", action="store_true")
    parser.add_argument("--model-name", default="Qwen3.8-27B")
    parser.add_argument("--sim-model", default="")
    parser.add_argument("--random-expand-frac", type=float, default=0.0)
    parser.add_argument("--probe-file", default="")
    parser.add_argument("--indices-file", default="")
    parser.add_argument("--max-contacts", type=int, default=0, help="hard cap on distinct contacts (0 = default 6)")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sim-base-url", default="")
    args = parser.parse_args()
    MODE = args.mode
    OUT = RUN / f"{MODE}{args.tag}_outputs"
    DONE = RUN / f"logs/{MODE}{args.tag}_done.jsonl"
    global PORT_BASE, TAG, MODEL_NAME, SIM_MODEL, SIM_BASE, RANDOM_EXPAND, PROBE_FILE, INDICES_FILE
    PORT_BASE = args.port_base
    TAG = args.tag
    MODEL_NAME = args.model_name
    SIM_MODEL = args.sim_model
    RANDOM_EXPAND = args.random_expand_frac
    PROBE_FILE = args.probe_file
    INDICES_FILE = args.indices_file
    SIM_BASE = args.sim_base_url
    os.environ["PEOPLEJOIN_REFERRAL_MASK"] = "1" if args.mask else "0"
    if args.base_url:
        os.environ["PLANNER_BASE_URL"] = args.base_url
    if args.temperature is not None:
        os.environ["PEOPLEJOIN_TEMPERATURE"] = str(args.temperature)
    if args.seed is not None:
        os.environ["PEOPLEJOIN_SEED"] = str(args.seed)
    if args.topk_k:
        os.environ["PEOPLEJOIN_TOPK_K"] = str(args.topk_k)
    os.environ["PEOPLEJOIN_REF_STYLE"] = args.ref_style
    os.environ["PEOPLEJOIN_VOI_DEREF"] = "1" if args.voi_deref else "0"
    os.environ["PEOPLEJOIN_CLARIFY"] = "1" if args.clarify else "0"
    os.environ["PEOPLEJOIN_CASCADE"] = "1" if args.cascade else "0"
    os.environ["PEOPLEJOIN_ASK_AMBIG"] = "1" if args.ask_ambig else "0"
    os.environ["PEOPLEJOIN_FREE"] = "1" if args.free else "0"
    os.environ["PEOPLEJOIN_INJECT_ONLY"] = "1" if args.inject_only else "0"
    os.environ["PEOPLEJOIN_BLIND_FOLLOW"] = "1" if args.blind_follow else "0"
    os.environ["PEOPLEJOIN_CLARIFY_NOINFO"] = "1" if args.clarify_noinfo else "0"
    os.environ["PEOPLEJOIN_ALPHA0_BROADEN"] = "1" if args.alpha0_broaden else "0"
    if args.max_contacts:
        os.environ["PEOPLEJOIN_MAX_CONTACTS"] = str(args.max_contacts)
    if INDICES_FILE:
        _all = json.load(open(INDICES_FILE))
        indices = [i for k, i in enumerate(_all) if k % args.workers == args.worker]
    else:
        indices = list(range(args.start + args.worker, args.end, args.workers))
    for index in indices:
        record = run_one(index, args.worker, args.attempt)
        append_done(record)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
