"""Image baselines (ImageNet-pretrained, timm).
Usage: python cnn.py --input {slo,oct,dual} --arch {resnet18,efficientnet_b0}
  slo / oct : one backbone on one modality.
  dual      : one backbone per modality, features concatenated (dual-branch).
"""
import argparse
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import common

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, choices=["slo", "oct", "dual"])
ap.add_argument("--arch", required=True, choices=["resnet18", "efficientnet_b0"])
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"


class Net(nn.Module):
    def __init__(self, n_branch):
        super().__init__()
        self.bb = nn.ModuleList([timm.create_model(a.arch, pretrained=True, in_chans=1, num_classes=0)
                                 for _ in range(n_branch)])
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(sum(b.num_features for b in self.bb), 2))

    def forward(self, x):  # x: B, n_branch, H, W
        return self.head(torch.cat([b(x[:, i:i + 1]) for i, b in enumerate(self.bb)], 1))


def stack(slo, oct_):
    return {"slo": slo[:, None], "oct": oct_[:, None], "dual": np.stack([slo, oct_], 1)}[a.input]


tr, te = common.load_table("training"), common.load_table("testing")
Xs, Xo = common.load_images(tr, "training")
Ts, To = common.load_images(te, "testing")
X, Xte = torch.from_numpy(stack(Xs, Xo)), torch.from_numpy(stack(Ts, To))
y = torch.from_numpy((tr["glaucoma"] == "yes").astype(np.int64).values)
yte = (te["glaucoma"] == "yes").astype(int).values
tr_i, va_i = common.split_80_20(tr)

model = Net(X.shape[1]).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
steps = a.epochs * (len(tr_i) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)


@torch.no_grad()
def predict(Xs_):
    model.eval()
    out = []
    for s in range(0, len(Xs_), 128):
        out.append(torch.softmax(model(Xs_[s:s + 128].float().to(dev) / 255), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    c = x.shape[1]
    x = x * (1 + 0.2 * (torch.rand(x.shape[0], c, 1, 1, device=x.device) - 0.5)) \
        + 0.1 * (torch.rand(x.shape[0], c, 1, 1, device=x.device) - 0.5)
    return x.clamp(0, 1)


best = (-1, None)
for ep in range(a.epochs):
    model.train()
    perm = np.random.permutation(tr_i)
    t0 = time.time()
    for s in range(0, len(perm) - a.bs + 1, a.bs):
        idx = perm[s:s + a.bs]
        xb = augment(X[idx].float().to(dev) / 255)
        loss = nn.functional.cross_entropy(model(xb), y[idx].to(dev))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    pv = predict(X[va_i])
    v = roc_auc_score(y[va_i].numpy(), pv)
    print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} val_auc {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if v > best[0]:  # keep the epoch with the best validation AUC; test probabilities are only stored, never used to select
        best = (v, (ep + 1, pv, predict(Xte)))

ep, pv, pt = best[1]
common.save_run(f"{a.input}_{a.arch}", y[va_i].numpy(), pv, yte, pt, te["race"].values, extra={"best_epoch": ep})
