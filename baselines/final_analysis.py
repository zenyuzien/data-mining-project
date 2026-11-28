"""Evaluation of the best model: curves, fold AUCs with bootstrap CIs, race and subgroup tables, data-size, shuffled labels."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import common
R = "_runs/"; M = ["slo", "oct"]; rng = np.random.default_rng(0)
te = common.load_table("testing"); y = (te["glaucoma"] == "yes").astype(int).values
race = te["race"].values
J = lambda n: json.load(open(R + n + ".json")); Z = lambda n: np.load(R + n + ".npz")
def auc(yy, p): return roc_auc_score(yy, p)
def boot(yy, p, n=500):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(yy), len(yy))
        if yy[i].min() != yy[i].max(): v.append(auc(yy[i], p[i]))
    return np.percentile(v, [2.5, 97.5])
out = {}
# train/validation curves (overfitting check)
fig, ax = plt.subplots(1, 2, figsize=(6.5, 1.7), sharey=True)
for k, E in enumerate([15, 30]):
    for m, ls in zip(M, ["-", "--"]):
        cs = [J(f"fin_cv{E}_{m}_f{f}")["curves"] for f in range(5)]
        tr = np.mean([[c["train_auc"] for c in cc] for cc in cs], 0)
        va = np.mean([[c["val_auc"] for c in cc] for cc in cs], 0)
        ax[k].plot(range(1, E + 1), tr, "k" + ls, label=f"{m.upper()} train")
        ax[k].plot(range(1, E + 1), va, color="0.5", ls=ls, label=f"{m.upper()} validation")
    ax[k].set_title(f"{E} epochs"); ax[k].set_xlabel("epoch")
ax[0].set_ylabel("AUC"); ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig("report/figs/curves.png", dpi=200)
fit = {}
for E in [15, 30]:
    for m in M:
        js = [J(f"fin_cv{E}_{m}_f{f}") for f in range(5)]
        fit[f"{E}_{m}"] = dict(train=np.mean([j["curves"][-1]["train_auc"] for j in js]),
            train_at_best=np.mean([j["curves"][j["best_epoch"] - 1]["train_auc"] for j in js]),
            val_best=np.mean([j["val_auc"] for j in js]), test=np.mean([j["auc"] for j in js]),
            best_epoch=np.mean([j["best_epoch"] for j in js]))
out["fit"] = fit
# SLO + OCT average per fold
res = {}
for E in [15, 30]:
    P = []; TH = []
    for f in range(5):
        zs = [Z(f"fin_cv{E}_{m}_f{f}") for m in M]
        P.append((zs[0]["p_test"] + zs[1]["p_test"]) / 2)
        TH.append(common.youden_threshold(zs[0]["y_val"], (zs[0]["p_val"] + zs[1]["p_val"]) / 2))
    P = np.array(P)
    aucs = [auc(y, p) for p in P]
    d = dict(auc_mean=np.mean(aucs), auc_std=np.std(aucs), per_modality={m: np.mean([J(f"fin_cv{E}_{m}_f{f}")["auc"] for f in range(5)]) for m in M})
    # CI: bootstrap over the test set, averaged over the 5 fold models
    bs = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(np.mean([auc(y[i], p[i]) for p in P]))
    d["ci"] = list(np.percentile(bs, [2.5, 97.5]))
    rows = {}
    def stats(mask, name):
        yy = y[mask]
        if yy.min() == yy.max(): return
        a = np.mean([auc(yy, p[mask]) for p in P])
        bs = []
        for _ in range(300):
            i = rng.integers(0, len(yy), len(yy))
            if yy[i].min() != yy[i].max(): bs.append(np.mean([auc(yy[i], p[mask][i]) for p in P]))
        sens = np.mean([(p[mask][yy == 1] >= t).mean() for p, t in zip(P, TH)])
        spec = np.mean([(p[mask][yy == 0] < t).mean() for p, t in zip(P, TH)])
        rows[name] = dict(n=int(mask.sum()), pos=int(yy.sum()), auc=a, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), sens=sens, spec=spec)
    stats(np.ones(len(y), bool), "All")
    for g in ["asian", "black", "white"]: stats(race == g, g)
    d["race"] = {k: rows[k] for k in ["All", "asian", "black", "white"]}
    sub = {}
    rows.clear()
    for g in te["gender"].unique(): stats(te["gender"].values == g, f"gender={g}")
    for g in te["ethnicity"].unique(): stats(te["ethnicity"].values == g, f"ethnicity={g}")
    for g in te["language"].unique(): stats(te["language"].values == g, f"language={g}")
    age = te["age"].values
    for lo, hi in [(0, 50), (50, 65), (65, 75), (75, 200)]: stats((age >= lo) & (age < hi), f"age {lo}-{hi}")
    for g in ["asian", "black", "white"]:
        for s in ["female", "male"]: stats((race == g) & (te["gender"].values == s), f"{g} {s}")
    # brightness quartiles (mean OCT pixel value)
    _, To = common.load_images(te, "testing"); br = To.reshape(len(To), -1).mean(1)
    q = np.percentile(br, [0, 25, 50, 75, 100])
    for k in range(4): stats((br >= q[k]) & (br <= q[k + 1]), f"brightness Q{k + 1}")
    d["sub"] = dict(rows)
    ra = [d["race"][g]["auc"] for g in ["asian", "black", "white"]]
    d["gap_max_min"] = max(ra) - min(ra)
    res[E] = d
out["cv"] = res
# data-size test
fr = {}
for f in [0.25, 0.5, 0.75]:
    v = []
    for s in [0, 1]:
        zs = [Z(f"fin_frac{f}_{m}_s{s}") for m in M]; v.append(auc(y, (zs[0]["p_test"] + zs[1]["p_test"]) / 2))
    fr[f] = (np.mean(v), np.std(v))
fr[1.0] = (res[15]["auc_mean"], res[15]["auc_std"])
out["frac"] = fr
# shuffled-label control
zs = [Z(f"fin_shuf_{m}_s0") for m in M]
out["shuffle"] = dict(auc=auc(y, (zs[0]["p_test"] + zs[1]["p_test"]) / 2), slo=auc(y, zs[0]["p_test"]), oct=auc(y, zs[1]["p_test"]))
json.dump(out, open("final_analysis.json", "w"), indent=1, default=float)
