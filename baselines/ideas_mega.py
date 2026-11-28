#!/usr/bin/env python
"""Round 2 driver: runs each experiment for seeds 0-2, one subprocess per run, so a crash never stops the rest. Usage: python ideas_mega.py [--only a,b] [--seeds 0] [--smoke] [--force]"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

RUNS, LOGS = common.OUT, os.path.join(HERE, "logs_ideas")
PM, J = "per_modality", "joint"
EXPERIMENTS = [
    # Direction 1: show the network the right place (DENet arXiv 1805.07549, M-Net arXiv 1801.00926)
    dict(name="disc_crop", kind=PM, args=["--view", "disc"], desc="112x112 crop around detected disc, upsampled to 224"),
    dict(name="polar_disc", kind=PM, args=["--view", "polar"], desc="polar transform around the disc (radius 0-64 px)"),
    dict(name="two_stream", kind=PM, args=["--view", "two_stream"], desc="whole image + disc crop, two backbones"),
    # Direction 2: use the pairing, train smarter
    dict(name="dual_plain", kind=J, args=["--input", "dual"], desc="joint two-branch EfficientNet-B0 (GAMMA arXiv 2202.06511)"),
    dict(name="dual_moddrop", kind=J, args=["--input", "dual", "--moddrop", "0.25"], desc="joint two-branch + modality dropout 0.25 (arXiv 2509.18284)"),
    dict(name="mutual_distill", kind=J, args=["--input", "dual", "--dml", "1.0"], desc="SLO and OCT networks with mutual distillation (arXiv 1706.00384)"),
    dict(name="ssl_xmodal", kind="ssl", args=[], desc="SLO<->OCT contrastive pretraining (30 ep), then fine-tune (Sukei et al. 2024, PMC11538269)"),
    dict(name="group_dro", kind=PM, args=["--groupdro", "0.1"], desc="group-DRO over race groups, eta 0.1 (arXiv 1911.08731)"),
]


def exists(run):
    return os.path.exists(os.path.join(RUNS, run + ".json"))


def tail(path, n=2000):
    try:
        return open(path, errors="replace").read()[-n:]
    except OSError:
        return ""


def run_job(args, run, timeout, failures):
    # one training run in its own process; True if its result file exists afterwards
    if exists(run) and not A.force:
        print(f"  [skip] {run} (done)", flush=True)
        return True
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, run + ".log")
    for extra in ([], ["--bs", "16"]):  # second attempt only after an out-of-memory failure
        cmd = [sys.executable, os.path.join(HERE, "ideas.py"), *args, "--name", run, *extra] + (["--smoke"] if A.smoke else [])
        t0 = time.time()
        try:
            with open(log, "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=HERE)
        except subprocess.TimeoutExpired:
            failures.append((run, f"timeout after {timeout}s"))
            print(f"  [TIMEOUT] {run}", flush=True)
            return False
        except Exception as ex:  # noqa: BLE001 - never let a launcher error stop the sweep
            failures.append((run, f"launcher error {type(ex).__name__}: {ex}"))
            return False
        if exists(run):
            print(f"  [ok] {run} ({time.time() - t0:.0f}s)", flush=True)
            return True
        if "out of memory" not in tail(log, 6000).lower():
            break
    failures.append((run, "crashed: " + " | ".join(tail(log, 600).strip().splitlines()[-3:])))
    print(f"  [FAILED] {run}", flush=True)
    return False


def combine(exp, seed):
    # average the SLO and OCT probabilities
    s = np.load(f"{RUNS}/{P}{exp}_slo_s{seed}.npz")
    o = np.load(f"{RUNS}/{P}{exp}_oct_s{seed}.npz")
    assert (s["y_test"] == o["y_test"]).all() and (s["race_test"] == o["race_test"]).all()
    common.save_run(f"{P}{exp}_s{seed}", s["y_val"], (s["p_val"] + o["p_val"]) / 2, s["y_test"], (s["p_test"] + o["p_test"]) / 2,
                    s["race_test"])


def aggregate():
    rows, refs = [], [("reference: EfficientNet-B0 baseline", "efficientnet_b0_rerun")]
    def collect(prefix, suffixes):
        out = []
        for sfx in suffixes:
            p = os.path.join(RUNS, f"{prefix}{sfx}.json")
            if os.path.exists(p):
                out.append(json.load(open(p)))
        return out
    entries = [(lab, collect("avg_", [f"{k}{s}" for s in ("", "_s1", "_s2")]), "") for lab, k in refs]
    entries += [(e["name"], collect(f"{P}{e['name']}_s", ["0", "1", "2"]), e["desc"]) for e in EXPERIMENTS]
    L = ["| Experiment | seeds | Avg AUC mean ± sd | per-seed | Sens | Spec | Asian | Black | White | what |", "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for lab, rs, desc in entries:
        if not rs:
            L.append(f"| {lab} | 0 | not run / failed | | | | | | | {desc} |")
            continue
        a = [r["auc"] for r in rs]
        m = lambda k: np.mean([r[k] for r in rs])
        sd = np.std(a, ddof=1) if len(a) > 1 else float("nan")
        L.append(f"| {lab} | {len(a)} | {np.mean(a):.3f} ± {sd:.3f} | {', '.join(f'{x:.3f}' for x in a)} | {m('sensitivity'):.3f} | "
                 f"{m('specificity'):.3f} | {m('auc_asian'):.3f} | {m('auc_black'):.3f} | {m('auc_white'):.3f} | {desc} |")
        out[lab] = dict(n=len(a), auc_mean=float(np.mean(a)), auc_sd=None if len(a) < 2 else float(sd), per_seed=a)
    if not A.smoke:
        open(os.path.join(HERE, "ideas_results.md"), "w").write("\n".join(L) + "\n")
        json.dump(out, open(os.path.join(HERE, "ideas_results.json"), "w"), indent=1)
    return "\n".join(L)


def run_experiment(exp, seed, failures):
    base = ["--seed", str(seed)]
    t = A.timeout
    if exp["kind"] == J:
        run_job(exp["args"] + base, f"{P}{exp['name']}_s{seed}", t, failures)
        return
    extra = []
    if exp["kind"] == "ssl":
        if not run_job(["--ssl_pretrain", "30"] + base, f"{P}ssl_s{seed}", t, failures):
            failures.append((f"{P}{exp['name']}_s{seed}", "skipped: pretraining failed"))
            return
        extra = ["--init", os.path.join(HERE, "_ckpt", f"{P}ssl_s{seed}.pt")]
    ok = [run_job(exp["args"] + extra + base + ["--input", m], f"{P}{exp['name']}_{m}_s{seed}", t, failures) for m in ("slo", "oct")]
    if all(ok):
        try:
            combine(exp["name"], seed)
        except Exception as ex:  # noqa: BLE001
            failures.append((f"{P}{exp['name']}_s{seed}", f"combine failed: {type(ex).__name__}: {ex}"))
    else:
        failures.append((f"{P}{exp['name']}_s{seed}", "skipped: a modality run failed"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--timeout", type=int, default=2400, help="seconds per training run")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    A = ap.parse_args()
    P = "smoke_" if A.smoke else ""
    seeds = [0] if A.smoke else [int(s) for s in A.seeds.split(",")]
    if A.smoke:
        A.timeout = min(A.timeout, 900)
    sel = [e for e in EXPERIMENTS if not A.only or e["name"] in A.only.split(",")]
    failures = []
    t_all = time.time()
    for exp in sel:
        print(f"=== {exp['name']}: {exp['desc']}", flush=True)
        for seed in seeds:
            try:
                run_experiment(exp, seed, failures)
            except Exception:  # noqa: BLE001 - belt and braces: nothing may stop the sweep
                failures.append((f"{exp['name']}_s{seed}", "driver exception: " + traceback.format_exc()[-400:]))
        try:
            aggregate()
        except Exception:  # noqa: BLE001
            print("aggregate failed:", traceback.format_exc()[-300:], flush=True)
    print(aggregate(), flush=True)
    fl = ["| run | why |", "|---|---|"] + [f"| {r} | {w.replace('|', '/')} |" for r, w in failures]
    if not A.smoke:
        open(os.path.join(HERE, "ideas_failures.md"), "w").write("\n".join(fl) + "\n")
    print(f"\n{len(failures)} failures\n" + "\n".join(fl), flush=True)
    if A.smoke:
        for f in glob.glob(os.path.join(RUNS, "smoke_*")) + glob.glob(os.path.join(HERE, "_ckpt", "smoke_*")):
            os.remove(f)
    print(f"ALL_DONE ({time.time() - t_all:.0f}s)", flush=True)
