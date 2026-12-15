"""Step 12: data figures 2-6 of the manuscript (matplotlib, 7.2 in page width).

Set FIG_DPI to change resolution (default 1000 dpi, the journal's minimum for line art).
"""
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import OUT, RES, FIG, CONDS, evaluation_ids, sheets_dir, pid, icc2

DPI = int(os.environ.get("FIG_DPI", "1000"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                     "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": DPI, "savefig.bbox": "tight", "pdf.fonttype": 42})
GREY = "#6B6B6B"
METH = {"avqi3": ("AVQI-3", "#E69F00", "o"), "cpps_cs": ("CPPS (speech)", "#56B4E9", "s"),
        "egemaps": ("eGeMAPS", "#009E73", "^"), "wavlm_base_plus": ("WavLM-Base+", "#999999", "v"),
        "wavlm_large": ("WavLM-Large", "#0072B2", "D"), "hubert_large": ("HuBERT-Large", "#D55E00", "P"),
        "whisper_small": ("Whisper-small", "#CC79A7", "X")}
CONDL = {"clean": "Clean", "pink20": "Noise\n20 dB", "pink10": "Noise\n10 dB", "reverb05": "Reverb\n0.5 s",
         "mic": "Phone\nmic", "phone_nb": "Phone\nline", "opus12": "VoIP\ncodec", "telehealth_combo": "Telehealth\nchain"}


def letter(ax, s, dx=-0.12):
    ax.text(dx, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def base(cfg):
    for k in METH:
        if cfg == k or cfg.startswith(k + "_"):
            return k


def nice(c):
    m = base(c)
    suf = c[len(m):].lstrip("_")
    return METH[m][0] + {"sentences": " · sentences", "whole": " · whole recording"}.get(suf, "")


lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
ids = evaluation_ids()
L = lab.loc[ids]
rng = np.random.default_rng(1)

# ---------------- Figure 2 ----------------
rs = pd.read_excel(f"{sheets_dir()}/cape_v_severity_only.xlsx")
rs.columns = [str(c).strip() for c in rs.columns]
rs["id"] = rs["File"].map(pid)
t1 = [c for c in rs.columns if re.fullmatch(r"(?i)rater\s*[123]\s*time\s*1", c)]
rs[t1] = rs[t1].apply(pd.to_numeric, errors="coerce")
rs = rs.dropna(subset=t1).drop_duplicates("id").set_index("id").join(lab["site"])
sites = L.groupby("site")["capev_severity"].median().sort_values(ascending=False).index.tolist()
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
for k, s in enumerate(sites):
    v = L.loc[L.site == s, "capev_severity"].to_numpy()
    a.scatter(k + rng.uniform(-0.16, 0.16, len(v)), v, s=9, color=GREY, alpha=0.5, lw=0)
    a.plot([k - 0.27, k + 0.27], [np.median(v)] * 2, color="black", lw=2)
a.set_xticks(range(len(sites)))
a.set_xticklabels([f"{s}\n(n = {int((L.site == s).sum())})" for s in sites])
a.set_ylabel("CAPE-V overall severity (0–100)")
a.set_ylim(-3, 103)
a.set_title("Severity distribution differs between sites")
letter(a, "a")
band = rs[rs[t1].mean(1) <= 48]
full = [icc2(rs.loc[rs.site == s, t1].to_numpy(float))[0] for s in sites]
bnd = [icc2(band.loc[band.site == s, t1].to_numpy(float))[0] for s in sites]
x = np.arange(len(sites))
b.scatter(x - 0.12, full, s=30, color="black", marker="o", label="All recordings", zorder=3)
b.scatter(x + 0.12, bnd, s=30, facecolor="white", edgecolor="black", marker="s", label="CAPE-V ≤ 48 only", zorder=3)
b.set_xticks(x)
b.set_xticklabels(sites)
b.set_ylim(0, 1)
b.set_ylabel("Inter-rater ICC(2,1)")
b.set_title("Experts agree least at site SJ")
b.legend(loc="upper left", handletextpad=0.2)
b.margins(x=0.08)
letter(b, "b", dx=-0.2)
fig.savefig(f"{FIG}/fig2_sites_reference.png")
plt.close(fig)

# ---------------- Figure 3 ----------------
S = pd.read_csv(f"{RES}/summary_clean.csv").set_index("config")
P = pd.read_csv(f"{RES}/site_probe.csv")


def site_acc(cfg):
    m = base(cfg)
    inp = cfg[len(m):].lstrip("_")
    if cfg == "avqi3":
        row = P[P.features.str.startswith("AVQI-3 index")]
    elif m == "egemaps":
        row = P[(P.features == "eGeMAPS") & (P.input == inp)]
    else:
        row = P[P.features.str.startswith(m + " (") & (P.input == inp)]
    return float(row["site_bal_acc"].iloc[0]) * 100


def drop(c):
    return S.loc[c, "cv_pearson"] - S.loc[c, "loso_pearson"]


rows3 = ["avqi3", "cpps_cs", "egemaps_sentences", "egemaps_whole"] + \
        [f"{m}_{v}" for m in ["wavlm_base_plus", "wavlm_large", "hubert_large", "whisper_small"] for v in ["sentences", "whole"]]
rows3 = sorted(rows3, key=lambda c: S.loc[c, "cv_pearson"])
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.95})
for yy, c in enumerate(rows3):
    nm, col, mk = METH[base(c)]
    cv, lo = S.loc[c, "cv_pearson"], S.loc[c, "loso_pearson"]
    a.plot([lo, cv], [yy, yy], color=col, lw=1.5, zorder=1)
    a.scatter(cv, yy, s=30, color=col, marker=mk, zorder=3, edgecolor="black", linewidth=0.4)
    a.scatter(lo, yy, s=30, facecolor="white", edgecolor=col, marker=mk, linewidth=1.2, zorder=3)
a.set_yticks(range(len(rows3)))
a.set_yticklabels([nice(c) for c in rows3])
a.set_xlabel("Pearson r with expert CAPE-V")
a.set_xlim(0.68, 0.96)
a.set_title("Learned models drop on unseen sites;\nfixed indices do not")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, mec="black", label="Random 5×5 CV"),
                  Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, label="Leave-one-site-out")],
         loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handletextpad=0.1, columnspacing=1.0)
letter(a, "a", dx=-0.75)
pairs = ["egemaps", "wavlm_base_plus", "wavlm_large", "hubert_large", "whisper_small"]
for m in pairs:
    s_, w_ = f"{m}_sentences", f"{m}_whole"
    col = METH[m][1]
    b.annotate("", xy=(site_acc(w_), drop(w_)), xytext=(site_acc(s_), drop(s_)),
               arrowprops=dict(arrowstyle="->", color=col, lw=1.3), zorder=2)
    b.scatter(site_acc(s_), drop(s_), s=30, marker="s", color=col, edgecolor="black", linewidth=0.4, zorder=3)
    b.scatter(site_acc(w_), drop(w_), s=34, marker="o", color=col, edgecolor="black", linewidth=0.4, zorder=3)
b.scatter(site_acc("avqi3"), drop("avqi3"), s=34, marker="D", color=METH["avqi3"][1], edgecolor="black", linewidth=0.4, zorder=3)
b.annotate("AVQI-3", (site_acc("avqi3"), drop("avqi3")), xytext=(6, 4), textcoords="offset points", fontsize=7)
b.axvline(20, color=GREY, ls=":", lw=1)
b.text(21, 0.03, "chance", color=GREY, fontsize=7, rotation=90, va="bottom", ha="left")
b.set_xlim(15, 100)
b.set_ylim(0, 0.085)
b.set_xlabel("Site identified from features\n(balanced accuracy, %)")
b.set_ylabel("Drop in r: random CV − unseen site")
b.set_title("Whole recordings reveal the site and drop\nmore than sentences (5 of 5 feature sets)")
b.legend(handles=[Line2D([], [], marker="s", ls="", color=GREY, label="Sentences"),
                  Line2D([], [], marker="o", ls="", color=GREY, label="Whole recording")] +
                 [Line2D([], [], color=METH[m][1], lw=2, label=METH[m][0]) for m in pairs],
         loc="upper left", bbox_to_anchor=(0.12, 1.0), handletextpad=0.3, handlelength=1.4, labelspacing=0.3)
letter(b, "b", dx=-0.22)
fig.savefig(f"{FIG}/fig3_site_shortcut.png")
plt.close(fig)

# ---------------- Figure 4 ----------------
D = pd.read_csv(f"{RES}/deg_summary.csv")
D = D[D.protocol == "loso"]
order = ["avqi3", "cpps_cs", "egemaps", "wavlm_base_plus", "wavlm_large", "hubert_large", "whisper_small"]
M = D.pivot(index="method", columns="cond", values="MAE").loc[order, CONDS]
fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 5.6), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.55})
im = a.imshow(M.to_numpy(), cmap="viridis", vmin=5, vmax=45, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.iat[i, j]
        a.text(j, i, f"{v:.2g}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7,
               color="white" if (v - 5) / 40 < 0.55 else "black")
a.set_xticks(range(len(CONDS)))
a.set_xticklabels([CONDL[c] for c in CONDS])
a.set_yticks(range(len(order)))
a.set_yticklabels([METH[m][0] for m in order])
a.tick_params(length=0)
for sp in a.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=a, fraction=0.03, pad=0.02)
cb.set_label("MAE (CAPE-V points)", fontsize=8)
cb.ax.tick_params(labelsize=7)
a.set_title("WavLM-Large stays below AVQI-3 error in every condition (unseen site)")
letter(a, "a", dx=-0.16)
Bm = ["avqi3", "cpps_cs", "wavlm_large", "whisper_small"]
for o, m in zip(np.linspace(-0.27, 0.27, len(Bm)), Bm):
    v = D[D.method == m].set_index("cond").loc[CONDS, "bias"]
    b.scatter(np.arange(len(CONDS)) + o, v, s=26, color=METH[m][1], marker=METH[m][2], edgecolor="black",
              linewidth=0.4, label=METH[m][0], zorder=3)
b.axhline(0, color="black", lw=0.8)
b.set_xticks(range(len(CONDS)))
b.set_xticklabels([CONDL[c] for c in CONDS])
b.set_ylabel("Bias: predicted − expert\n(CAPE-V points)")
b.set_title("AVQI-3 and CPPS overestimate severity in noise and reverberation")
b.set_ylim(-14, 64)
b.margins(x=0.03)
b.legend(ncol=4, loc="upper right", handletextpad=0.1, columnspacing=0.8)
letter(b, "b", dx=-0.16)
fig.savefig(f"{FIG}/fig4_degradation.png")
plt.close(fig)

# ---------------- Figure 5 ----------------
PR = pd.read_csv(f"{RES}/deg_predictions.csv")
PR = PR[PR.protocol == "loso"]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey=True, gridspec_kw={"hspace": 0.35, "wspace": 0.08})
for i, m in enumerate(["avqi3", "wavlm_large"]):
    for j, c in enumerate(["clean", "telehealth_combo"]):
        ax = axs[i, j]
        g = PR[(PR.method == m) & (PR.cond == c)].dropna(subset=["pred"])
        mean, diff = (g.pred + g.y) / 2, g.pred - g.y
        bi, sd = diff.mean(), diff.std()
        ax.scatter(mean, diff, s=8, color=METH[m][1], alpha=0.6, lw=0)
        ax.axhline(bi, color="black", lw=1.1)
        ax.axhline(0, color=GREY, lw=0.6, ls=":")
        for lim in (bi - 1.96 * sd, bi + 1.96 * sd):
            ax.axhline(lim, color="black", lw=0.8, ls="--")
        ax.text(0.98, 0.04, f"bias {bi:+.1f}\nLoA {bi - 1.96 * sd:+.0f} to {bi + 1.96 * sd:+.0f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        ax.set_title(f"{METH[m][0]} · {'clean recording' if c == 'clean' else 'telehealth chain'} (n = {len(g)})")
        if j == 0:
            ax.set_ylabel("Predicted − expert\n(CAPE-V points)")
        if i == 1:
            ax.set_xlabel("Mean of predicted and expert severity")
        letter(ax, "abcd"[i * 2 + j], dx=-0.16 if j == 0 else -0.06)
fig.savefig(f"{FIG}/fig5_bland_altman.png")
plt.close(fig)

# ---------------- Figure 6 ----------------
CB = pd.read_csv(f"{RES}/conformal_coverage.csv")
CB = CB[CB.protocol == "loso"]
Cm = ["avqi3", "wavlm_large", "whisper_small"]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
for o, m in zip(np.linspace(-0.2, 0.2, len(Cm)), Cm):
    v = CB[CB.method == m].set_index("cond").loc[CONDS, "coverage"] * 100
    ax.scatter(np.arange(len(CONDS)) + o, v, s=28, color=METH[m][1], marker=METH[m][2], edgecolor="black",
               linewidth=0.4, label=METH[m][0], zorder=3)
ax.axhline(90, color="black", lw=0.8, ls="--")
ax.text(len(CONDS) - 0.5, 91, "target 90%", fontsize=7, ha="right", va="bottom")
ax.set_xticks(range(len(CONDS)))
ax.set_xticklabels([CONDL[c] for c in CONDS])
ax.set_ylim(0, 100)
ax.set_ylabel("Interval coverage (%)")
ax.set_title("AVQI-3 intervals fail under noise; embedding models degrade less (unseen site)")
ax.legend(ncol=3, loc="lower left", handletextpad=0.1)
ax.margins(x=0.03)
fig.savefig(f"{FIG}/fig6_conformal_coverage.png")
plt.close(fig)
print("Saved:", sorted(f for f in os.listdir(FIG) if f.endswith(".png")))
