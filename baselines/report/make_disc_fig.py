"""Disc-finder figure: OCT image with the detected 112x112 box and the thick-vessel map."""
import glob, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, grey_closing

ROOT = glob.glob("/home/rushi/dm/extracted/*/fairdomain")[0]
df = pd.read_csv(f"{ROOT}/data_summary.csv")
tr = df[df.use == "training"].reset_index(drop=True)


def thick_map(im):  # same as find_disc in ideas.py
    f = gaussian_filter(im.astype(np.float32), 1.0)
    return gaussian_filter(grey_closing(f, size=(17, 17)) - f, 8)


def centre(d):
    m = np.zeros(d.shape, bool)
    m[36:188, 36:188] = True
    return np.unravel_index(np.argmax(np.where(m, d, -1e9)), d.shape)


def show(ax_pair, i):
    im = np.load(f"{ROOT}/Training/{tr.filename[i]}")["oct_fundus"]
    d = thick_map(im)
    cy, cx = centre(d)
    ax_pair[0].imshow(im, cmap="gray")
    ax_pair[0].add_patch(plt.Rectangle((cx - 56, cy - 56), 112, 112, fill=False, ec="red", lw=1.8))
    ax_pair[1].imshow(d, cmap="gray")
    ax_pair[1].plot([cx], [cy], "r+", ms=14, mew=2)
    for a in ax_pair:
        a.axis("off")


if len(sys.argv) > 1:   # candidate sheet: python make_disc_fig.py cands
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
    for k in range(8):
        show((ax[0, k], ax[1, k]), k * 7)
        ax[0, k].set_title(str(k * 7), fontsize=8)
    plt.tight_layout()
    plt.savefig("figs/disc_cands.png", dpi=60)
else:
    i = 7
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.9))
    show(ax, i)
    ax[0].set_title("OCT image, detected box", fontsize=9)
    ax[1].set_title("thick-vessel map", fontsize=9)
    plt.tight_layout(pad=1.0)
    plt.savefig("figs/disc_finder.png", dpi=170, bbox_inches="tight", pad_inches=0.08)
