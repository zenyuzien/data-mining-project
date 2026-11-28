"""One training run for Round 2 and the final evaluation: EfficientNet-B0, baseline recipe, one flag per idea. Run by ideas_mega.py / final_study.sh."""
import argparse
import math
import os
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.metrics import roc_auc_score

import common

ap = argparse.ArgumentParser()
ap.add_argument("--input", choices=["slo", "oct", "dual"], default="slo")
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--view", default="whole", choices=["whole", "disc", "polar", "two_stream"], help="what the network sees")
ap.add_argument("--moddrop", type=float, default=0.0, help="dual only: probability of hiding each modality")
ap.add_argument("--dml", type=float, default=0.0, help="dual only: mutual-distillation weight")
ap.add_argument("--groupdro", type=float, default=0.0, help="group-DRO step size over the 3 race groups")
ap.add_argument("--ssl_pretrain", type=int, default=0, help="epochs of SLO<->OCT contrastive pretraining (no fine-tuning)")
ap.add_argument("--init", default="", help="start the backbones from an --ssl_pretrain checkpoint")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--fold", type=int, default=-1, help=">=0: use fold k of a 5-fold stratified CV (label x race) over the training set")
ap.add_argument("--train_frac", type=float, default=1.0, help="train on this random fraction of the training split")
ap.add_argument("--shuffle_labels", action="store_true", help="control: shuffle the glaucoma labels among the training patients")
ap.add_argument("--viz", action="store_true", help="save a picture of the disc detector and exit")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
H = 224
HERE = os.path.dirname(os.path.abspath(__file__))

tr, te = common.load_table("training"), common.load_table("testing")
Xs, Xo = common.load_images(tr, "training")
Ts, To = common.load_images(te, "testing")
tr_i, va_i = common.split_80_20(tr)
if a.fold >= 0:
    from sklearn.model_selection import StratifiedKFold
    strata = (tr["glaucoma"] + "_" + tr["race"]).values
    tr_i, va_i = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tr)), strata))[a.fold]
if a.train_frac < 1.0:
    tr_i = np.random.default_rng(a.seed).permutation(tr_i)[:int(a.train_frac * len(tr_i))]
if a.smoke:  # tiny subsets so the whole pipeline can be tested in a minute
    rng = np.random.default_rng(0)
    tr_i, va_i = rng.permutation(tr_i)[:192], rng.permutation(va_i)[:96]
    keep = rng.permutation(len(te))[:1000]
    te, Ts, To = te.iloc[keep].reset_index(drop=True), Ts[keep], To[keep]
    a.epochs = 1
y = torch.from_numpy((tr["glaucoma"] == "yes").astype(np.int64).values)
yte = (te["glaucoma"] == "yes").astype(int).values
if a.shuffle_labels:
    y = y.clone()
    y[tr_i] = y[np.random.default_rng(a.seed + 999).permutation(tr_i)]
grp = torch.from_numpy(tr["race"].map({"asian": 0, "black": 1, "white": 2}).values)


def find_disc(oct_):
    """Disc centre = strongest thick-vessel spot (grey closing minus image, smoothed) in the central region."""
    from scipy.ndimage import grey_closing
    out = []
    for im in oct_:
        f = gaussian_filter(im.astype(np.float32), 1.0)
        d = gaussian_filter(grey_closing(f, size=(17, 17)) - f, 8)
        m = np.zeros(d.shape, bool)
        m[36:188, 36:188] = True
        out.append(np.unravel_index(np.argmax(np.where(m, d, -1e9)), d.shape))
    return np.array(out)


def crop_view(img, ctr, half=56):
    out = np.empty_like(img)
    for i, (im, (cy, cx)) in enumerate(zip(img, ctr)):
        y0, x0 = int(np.clip(cy - half, 0, H - 2 * half)), int(np.clip(cx - half, 0, H - 2 * half))
        c = torch.from_numpy(np.ascontiguousarray(im[y0:y0 + 2 * half, x0:x0 + 2 * half]))[None, None].float()
        out[i] = F.interpolate(c, size=(H, H), mode="bilinear", align_corners=False)[0, 0].round().clamp(0, 255).byte().numpy()
    return out


def polar_view(img, ctr, r0, r1):  # polar view of the disc: DENet arXiv 1805.07549, M-Net arXiv 1801.00926
    rr, th = np.linspace(r0, r1, H)[:, None], np.linspace(0, 2 * np.pi, H, endpoint=False)[None, :]
    sy, sx = np.sin(th) * rr, np.cos(th) * rr
    out = np.empty_like(img)
    for i, (im, (cy, cx)) in enumerate(zip(img, ctr)):
        out[i] = np.clip(map_coordinates(im.astype(np.float32), [cy + sy, cx + sx], order=1, mode="nearest"), 0, 255).astype(np.uint8)
    return out


if a.viz:  # sanity picture of the disc detector
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ii = np.random.default_rng(1).choice(len(Xs), 24, replace=False)
    c = find_disc(Xo[ii])
    fig, ax = plt.subplots(4, 6, figsize=(14, 9.5))
    for k, axx in enumerate(ax.ravel()):
        axx.imshow(Xs[ii[k]], cmap="gray")
        axx.add_patch(plt.Rectangle((c[k][1] - 56, c[k][0] - 56), 112, 112, fill=False, ec="red", lw=1.5))
        axx.axis("off")
    plt.tight_layout()
    os.makedirs(f"{HERE}/_viz", exist_ok=True)
    plt.savefig(f"{HERE}/_viz/disc_detect.png", dpi=60)
    raise SystemExit(0)


# SLO<->OCT contrastive pretraining (idea from Sukei et al. 2024, PMC11538269)
def ssl_pretrain():
    enc = nn.ModuleDict({m: timm.create_model("efficientnet_b0", pretrained=True, in_chans=1, num_classes=0) for m in ("slo", "oct")}).to(dev)
    proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(1280, 512), nn.ReLU(), nn.Linear(512, 128)) for m in ("slo", "oct")}).to(dev)
    bs = 2 * a.bs   # 64 by default (the driver's out-of-memory retry halves it)
    steps = a.ssl_pretrain * (len(tr_i) // bs)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.15)
    Xs_t, Xo_t = torch.from_numpy(Xs), torch.from_numpy(Xo)
    scaler = torch.amp.GradScaler("cuda")
    last = float("nan")
    for ep in range(a.ssl_pretrain):
        enc.train()
        perm = np.random.permutation(tr_i)
        for s in range(0, len(perm) - bs + 1, bs):
            idx = perm[s:s + bs]
            z = {}
            with torch.autocast("cuda", dtype=torch.float16):   # fp16 autocast keeps memory low
                for m, X_ in (("slo", Xs_t), ("oct", Xo_t)):  # independent augmentation per modality
                    x = augment(X_[idx][:, None].float().to(dev) / 255)
                    z[m] = F.normalize(proj[m](enc[m](x)).float(), dim=1)
            logits = z["slo"] @ z["oct"].T / 0.1
            tgt = torch.arange(len(idx), device=dev)
            loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            last = loss.item()
        print(f"ssl epoch {ep + 1}/{a.ssl_pretrain} loss {last:.3f}", flush=True)
    os.makedirs(f"{HERE}/_ckpt", exist_ok=True)
    torch.save({m: enc[m].state_dict() for m in enc}, f"{HERE}/_ckpt/{a.name}.pt")
    os.makedirs(common.OUT, exist_ok=True)
    import json
    json.dump({"name": a.name, "final_loss": last}, open(f"{common.OUT}/{a.name}.json", "w"))


def augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    c = x.shape[1]
    x = x * (1 + 0.2 * (torch.rand(x.shape[0], c, 1, 1, device=x.device) - 0.5)) \
        + 0.1 * (torch.rand(x.shape[0], c, 1, 1, device=x.device) - 0.5)
    return x.clamp(0, 1)


if a.ssl_pretrain:
    ssl_pretrain()
    raise SystemExit(0)

inputs = ["slo", "oct"] if a.input == "dual" else [a.input]  # dual = two-branch fusion, GAMMA arXiv 2202.06511
ctr_tr = ctr_te = None
if a.view != "whole":
    ctr_tr, ctr_te = find_disc(Xo), find_disc(To)   # detected on the OCT-derived image (clean vessel pattern)


def build(slo, oct_, ctr):
    arrs, bmod = [], []
    for m in inputs:
        v = {"slo": slo, "oct": oct_}[m]
        if a.view == "whole":
            arrs.append(v); bmod.append(m)
        elif a.view == "disc":
            arrs.append(crop_view(v, ctr)); bmod.append(m)
        elif a.view == "polar":
            arrs.append(polar_view(v, ctr, 0, 64)); bmod.append(m)
        else:  # two_stream: whole image + disc crop streams, as in DENet arXiv 1805.07549
            arrs += [v, crop_view(v, ctr)]; bmod += [m, m]
    return torch.from_numpy(np.stack(arrs, 1)), bmod


X, bmod = build(Xs, Xo, ctr_tr)
Xte, _ = build(Ts, To, ctr_te)
nb = X.shape[1]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = nn.ModuleList([timm.create_model("efficientnet_b0", pretrained=True, in_chans=1, num_classes=0) for _ in range(nb)])
        if a.init:
            sd = torch.load(a.init, map_location="cpu")
            for b, m in zip(self.bb, bmod):
                b.load_state_dict(sd[m])
        nf = sum(b.num_features for b in self.bb)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, 2))
        if a.dml:
            self.bheads = nn.ModuleList([nn.Sequential(nn.Dropout(0.3), nn.Linear(b.num_features, 2)) for b in self.bb])
        if a.moddrop > 0:
            self.tok = nn.Parameter(torch.zeros(nb, self.bb[0].num_features))

    def forward(self, x):
        fs = [b(x[:, i:i + 1]) for i, b in enumerate(self.bb)]
        o = {}
        if a.dml:
            o["branch"] = [h(f) for h, f in zip(self.bheads, fs)]
        if a.moddrop > 0 and self.training and nb == 2:  # modality dropout with a learnable token, arXiv 2509.18284
            r = torch.rand(x.shape[0], device=x.device)
            drop = [r < a.moddrop, (r >= a.moddrop) & (r < 2 * a.moddrop)]   # never both missing
            fs = [torch.where(d[:, None], self.tok[i].expand_as(f), f) for i, (d, f) in enumerate(zip(drop, fs))]
        f = torch.cat(fs, 1)
        o.update(logits=self.head(f))
        return o


model = Net().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
steps = a.epochs * (len(tr_i) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
q = torch.ones(3, device=dev) / 3   # group-DRO weights


def loss_fn(o, idx):
    yb = y[idx].to(dev)
    if a.dml:  # deep mutual learning, arXiv 1706.00384
        lp = [F.log_softmax(b, 1) for b in o["branch"]]
        kl = F.kl_div(lp[0], F.softmax(o["branch"][1].detach(), 1), reduction="batchmean") \
            + F.kl_div(lp[1], F.softmax(o["branch"][0].detach(), 1), reduction="batchmean")
        return sum(F.cross_entropy(b, yb) for b in o["branch"]) + a.dml * kl
    per = F.cross_entropy(o["logits"], yb, reduction="none")
    if a.groupdro > 0:  # group-DRO, arXiv 1911.08731
        global q
        g = grp[idx].to(dev)
        present = torch.stack([(g == k).any() for k in range(3)]).float()
        gl = torch.stack([per[g == k].mean() if (g == k).any() else per.new_zeros(()) for k in range(3)])
        with torch.no_grad():
            q = q * torch.exp(a.groupdro * gl.detach() * present)
            q = q / q.sum()
        loss = (q * gl).sum()
    else:
        loss = per.mean()
    return loss


def score(o):
    if a.dml:
        return {"main": sum(F.softmax(b, 1)[:, 1] for b in o["branch"]) / 2, "slo": F.softmax(o["branch"][0], 1)[:, 1],
                "oct": F.softmax(o["branch"][1], 1)[:, 1]}
    return {"main": F.softmax(o["logits"], 1)[:, 1]}


@torch.no_grad()
def predict(X_):
    model.eval()
    out = {}
    for s in range(0, len(X_), 128):
        for k, v in score(model(X_[s:s + 128].float().to(dev) / 255)).items():
            out.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


best = (-1, None)
curves = []
tr_sub = np.random.default_rng(123).permutation(tr_i)[:600]   # fixed training subset for the train-AUC curve
for ep in range(a.epochs):
    model.train()
    perm = np.random.permutation(tr_i)
    t0 = time.time()
    ep_losses = []
    for s in range(0, len(perm) - a.bs + 1, a.bs):
        idx = perm[s:s + a.bs]
        loss = loss_fn(model(augment(X[idx].float().to(dev) / 255)), idx)
        ep_losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    pv = predict(X[va_i])
    v = roc_auc_score(y[va_i].numpy(), pv["main"])
    ptr = predict(X[tr_sub])["main"]                     # training data, eval mode, no augmentation
    curves.append(dict(epoch=ep + 1, train_loss=float(np.mean(ep_losses)), train_auc=float(roc_auc_score(y[tr_sub].numpy(), ptr)),
                       val_auc=float(v)))
    print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} val_auc {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if v > best[0]:  # best validation epoch; test predictions are only stored, never used to select
        best = (v, (ep + 1, pv, predict(Xte)))

ep, pv, pt = best[1]
extra = {"best_epoch": ep, "curves": curves, "n_train": int(len(tr_i)), "fold": a.fold, "train_frac": a.train_frac}
if a.fold >= 0:
    np.save(f"{common.OUT}/{a.name}_vaidx.npy", va_i)
if a.dml:
    extra.update(slo_auc=float(roc_auc_score(yte, pt["slo"])), oct_auc=float(roc_auc_score(yte, pt["oct"])))
common.save_run(a.name, y[va_i].numpy(), pv["main"], yte, pt["main"], te["race"].values, extra=extra)
