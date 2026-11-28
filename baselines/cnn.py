"""Image baselines and Round 1 models (timm, ImageNet-pretrained): one backbone on SLO, OCT, or both (dual). Usage: python cnn.py --input {slo,oct,dual} --arch ARCH"""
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
ap.add_argument("--arch", required=True, choices=["resnet18", "efficientnet_b0", "dinov2_s", "dinov2_b"])
ap.add_argument("--crop", type=float, default=1.0, help="fraction of each side kept, centred (1.0 = whole image)")
ap.add_argument("--resize", action="store_true", help="upsample the crop back to 224x224")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="", help="extra name suffix")
ap.add_argument("--recipe", default="plain", choices=["plain", "vit"], help="vit = ViT fine-tuning recipe (layer-wise lr decay, warm-up + cosine, drop-path, label smoothing, fp16)")
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--llrd", type=float, default=0.75, help="layer-wise lr decay factor (vit recipe)")
ap.add_argument("--head_mult", type=float, default=5.0, help="head lr = lr x this (vit recipe)")
ap.add_argument("--warmup", type=float, default=3.0, help="warm-up epochs (vit recipe)")
ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
ap.add_argument("--drop_path", type=float, default=0.0)
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
VIT = a.recipe == "vit"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


# DINOv2 backbones: Hou et al., arXiv 2502.06289 (DINOv2-Base beat RETFound on glaucoma)
TIMM = {"resnet18": ("resnet18", {}), "efficientnet_b0": ("efficientnet_b0", {}),
        "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
        "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", {"img_size": 224})}


class Net(nn.Module):
    def __init__(self, n_branch):
        super().__init__()
        name, kw = TIMM[a.arch]
        self.bb = nn.ModuleList([timm.create_model(name, pretrained=True, in_chans=3 if VIT else 1, num_classes=0,
                                                **({**kw, "drop_path_rate": a.drop_path} if a.drop_path > 0 else kw))
                                 for _ in range(n_branch)])
        nf = sum(b.num_features for b in self.bb)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, 2))

    @staticmethod
    def prep(x):  # vit recipe: grey channel copied to 3 channels, ImageNet mean/std
        return (x.repeat(1, 3, 1, 1) - MEAN) / STD if VIT else x

    def forward(self, x):  # x: B, n_branch, H, W -> class logits
        f = torch.cat([b(self.prep(x[:, i:i + 1])) for i, b in enumerate(self.bb)], 1)
        return self.head(f)


def center_crop(img):  # img: N,H,W uint8 numpy
    if a.crop >= 1.0:
        return img
    n, h, w = img.shape
    ch, cw = int(round(h * a.crop)), int(round(w * a.crop))
    t, l = (h - ch) // 2, (w - cw) // 2
    img = img[:, t:t + ch, l:l + cw]
    if a.resize:
        out = []
        for s in range(0, n, 256):
            x = torch.from_numpy(np.ascontiguousarray(img[s:s + 256]))[:, None].float()
            out.append(nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
                       .round().clamp(0, 255).byte()[:, 0].numpy())
        img = np.concatenate(out)
    return img


SUFFIX = ("" if a.crop >= 1.0 else f"_c{int(round(a.crop * 100))}" + ("up" if a.resize else "")) \
    + (f"_{a.tag}" if a.tag else "") + (f"_s{a.seed}" if a.seed else "")


def stack(slo, oct_):
    slo, oct_ = center_crop(slo), center_crop(oct_)
    return {"slo": slo[:, None], "oct": oct_[:, None], "dual": np.stack([slo, oct_], 1)}[a.input]


tr, te = common.load_table("training"), common.load_table("testing")
Xs, Xo = common.load_images(tr, "training")
Ts, To = common.load_images(te, "testing")
X, Xte = torch.from_numpy(stack(Xs, Xo)), torch.from_numpy(stack(Ts, To))
y = torch.from_numpy((tr["glaucoma"] == "yes").astype(np.int64).values)
yte = (te["glaucoma"] == "yes").astype(int).values
tr_i, va_i = common.split_80_20(tr)

model = Net(X.shape[1]).to(dev)
steps = a.epochs * (len(tr_i) // a.bs)
if not VIT:
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
else:
    import math
    nb = len(model.bb[0].blocks)
    groups = {}
    for b in model.bb:
        for n, prm in b.named_parameters():
            if n.startswith("blocks."):
                layer = int(n.split(".")[1]) + 1
            elif n.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token", "mask_token")):
                layer = 0
            else:
                layer = nb + 1
            wd = 0.0 if (prm.ndim <= 1 or n in ("cls_token", "pos_embed")) else a.wd
            groups.setdefault((layer, wd), dict(params=[], lr=a.lr * a.llrd ** (nb + 1 - layer), weight_decay=wd))["params"].append(prm)
    groups = list(groups.values())
    groups.append(dict(params=list(model.head.parameters()), lr=a.lr * a.head_mult, weight_decay=a.wd))
    opt = torch.optim.AdamW(groups)
    wu = int(a.warmup * (len(tr_i) // a.bs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / wu if s < wu else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, steps - wu))))
scaler = torch.amp.GradScaler("cuda", enabled=VIT)


@torch.no_grad()
def predict(Xs_):
    model.eval()
    out = []
    for s in range(0, len(Xs_), 128):
        with torch.autocast("cuda", dtype=torch.float16, enabled=VIT):
            lg = model(Xs_[s:s + 128].float().to(dev) / 255)
        out.append(torch.softmax(lg.float(), 1)[:, 1].cpu())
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
        with torch.autocast("cuda", dtype=torch.float16, enabled=VIT):
            logits = model(xb)
        loss = nn.functional.cross_entropy(logits.float(), y[idx].to(dev), label_smoothing=a.ls)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
    pv = predict(X[va_i])
    v = roc_auc_score(y[va_i].numpy(), pv)
    print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} val_auc {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if v > best[0]:  # best validation epoch; test probabilities are stored, never used to select
        best = (v, (ep + 1, pv, predict(Xte)))

ep, pv, pt = best[1]
common.save_run(f"{a.input}_{a.arch}{SUFFIX}", y[va_i].numpy(), pv, yte, pt, te["race"].values, extra={"best_epoch": ep})
