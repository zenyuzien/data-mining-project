"""Build figs/samples.png and tables/*.tex for report.tex from the run JSONs."""
import glob, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "_runs")
ROOT = glob.glob("/home/rushi/dm/extracted/*/fairdomain")[0]
os.makedirs(f"{HERE}/figs", exist_ok=True)
os.makedirs(f"{HERE}/tables", exist_ok=True)
g = lambda n: json.load(open(f"{R}/{n}.json"))

# sample figure: first training patient per (label, race)
df = pd.read_csv(f"{ROOT}/data_summary.csv")
tr = df[df.use == "training"].reset_index(drop=True)
fig, ax = plt.subplots(2, 6, figsize=(9.2, 3.5))
for j, (lab, race) in enumerate([(l, r) for l in ("no", "yes") for r in ("asian", "black", "white")]):
    row = tr[(tr.glaucoma == lab) & (tr.race == race)].iloc[0]
    d = np.load(f"{ROOT}/Training/{row.filename}")
    for r_, key in enumerate(("slo_fundus", "oct_fundus")):
        ax[r_, j].imshow(d[key], cmap="gray", vmin=0, vmax=255)
        ax[r_, j].axis("off")
    ax[0, j].set_title(f"{'glaucoma' if lab == 'yes' else 'no glaucoma'}\n{race}", fontsize=8)
ax[0, 0].text(-0.07, 0.5, "SLO", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
ax[1, 0].text(-0.07, 0.5, "OCT", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
plt.tight_layout(pad=0.4)
plt.savefig(f"{HERE}/figs/samples.png", dpi=170)
plt.close()

# baselines table
RW = [("SLO images", "ResNet-18", "slo_resnet18"), ("SLO images", "EfficientNet-B0", "slo_efficientnet_b0"),
      ("OCT images", "ResNet-18", "oct_resnet18"), ("OCT images", "EfficientNet-B0", "oct_efficientnet_b0"),
      ("SLO + OCT fusion", "Probability Averaging (ResNet-18)", "avg_resnet18"),
      ("SLO + OCT fusion", "Probability Averaging (EfficientNet-B0)", "avg_efficientnet_b0"),
      ("SLO + OCT fusion", "Dual-Branch ResNet-18", "dual_resnet18")]
L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule", "Input & Model & AUC & Sens. & Spec. & Asian & Black & White\\\\", "\\midrule"]
prev = None
for inp, lab, run in RW:
    r = g(run)
    if prev and inp != prev:
        L.append("\\midrule")
    prev = inp
    L.append(f"{inp} & {lab} & {r['auc']:.3f} & {r['sensitivity']:.3f} & {r['specificity']:.3f} & {r['auc_asian']:.3f} & {r['auc_black']:.3f} & {r['auc_white']:.3f}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{HERE}/tables/ws_baselines.tex", "w").write("\n".join(L))


# round 1 table (3 seeds)
def runs(key):
    return [g(key + s) for s in ("", "_s1", "_s2")] if key.startswith("avg_") else [g(f"{key}_s{s}") for s in (0, 1, 2)]


def ms(rs):
    a = [r["auc"] for r in rs]
    return f"{np.mean(a):.3f} $\\pm$ {np.std(a, ddof=1):.3f}"


V1 = [("1. Plain baseline", "efficientnet_b0", "_rerun"), ("2. DINOv2-Small, lr 5e-4", "dinov2_s", "_dino5e4"),
      ("3. DINOv2-Small, lr 1e-4", "dinov2_s", "_dino1e4"), ("4. DINOv2-Base, ViT recipe", "dinov2_b", "_vit")]
L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.9cm}ccc@{}}", "\\toprule", "\\textbf{Model} & \\textbf{SLO} & \\textbf{OCT} & \\textbf{SLO+OCT avg.}\\\\", "\\midrule"]
for lab, arch, suf in V1:
    cells = []
    for pre in ("slo", "oct", "avg"):
        a = [g(f"{pre}_{arch}{suf}{s}")["auc"] for s in ("", "_s1", "_s2")]
        cells.append(f"{np.mean(a):.3f} $\\pm$ {np.std(a, ddof=1):.3f}")
    L.append(f"{lab} & {cells[0]} & {cells[1]} & \\textbf{{{cells[2]}}}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{HERE}/tables/ws_round1.tex", "w").write("\n".join(L))


# round 2 tables
def wtable(name, rows, best=None):
    L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{1.7cm}>{\\raggedright\\arraybackslash}p{3.7cm}r@{}}", "\\toprule", "\\textbf{Idea} & \\textbf{What we did} & \\textbf{Test AUC}\\\\", "\\midrule"]
    for lab, desc, key in rows:
        txt = ms(runs(key))
        if key == best:
            txt = "\\textbf{" + txt + "}"
        L.append(f"{lab} & {desc} & {txt}\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{HERE}/tables/{name}.tex", "w").write("\n".join(L))


BASE = ("Plain baseline", "Baseline setup: EfficientNet-B0, one SLO model and one OCT model, scores averaged", "avg_efficientnet_b0_rerun")
wtable("ws_d2", [BASE, ("Disc crop", "Crop a 112$\\times$112 box around the detected optic disc, enlarge to 224", "disc_crop"),
                 ("Polar view", "Unwrap the disc area into polar coordinates (cup and rim become stripes)", "polar_disc"),
                 ("Whole + crop", "Two networks per modality: one sees the whole SLO (or OCT) image, one sees the disc crop", "two_stream")], best="two_stream")
wtable("ws_d3", [("Joint model", "One network with two branches (SLO and OCT) trained together; the reference for the next two", "dual_plain"),
                 ("Hide a modality", "Joint model; during training randomly hide SLO or OCT features (25\\% each)", "dual_moddrop"),
                 ("Teach each other", "SLO and OCT networks trained together, each also copying the other's predictions", "mutual_distill"),
                 ("Pretrain on pairs", "First learn which SLO goes with which OCT (30 epochs, no labels), then fine-tune", "ssl_xmodal"),
                 ("Protect worst group", "Group-DRO: training focuses on the race group with the highest loss", "group_dro")])
print("assets ok")
