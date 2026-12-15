"""Figure 1: pseudo-3D study framework (schematic; no data are plotted). Needs only numpy and matplotlib."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, Rectangle, FancyBboxPatch, Circle, FancyArrowPatch, Arc
from matplotlib.colors import to_rgb

OUTDIR = os.environ.get("FIG_OUT", os.path.join(os.environ.get("PVQD_ROOT", os.path.join(os.getcwd(), "pvqd_benchmark")), "figures"))
os.makedirs(OUTDIR, exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", "1000"))
plt.rcParams.update({"font.family": "DejaVu Sans"})
INK = "#1A1A1A"
DX, DY = 0.24, 0.18


def shade(c, f):
    r, g, b = to_rgb(c)
    if f >= 1:
        return (r + (1 - r) * (f - 1), g + (1 - g) * (f - 1), b + (1 - b) * (f - 1))
    return (r * f, g * f, b * f)


def small_box(ax, x, y, w, h, c, d=0.4, z=4):
    dx, dy = DX * d, DY * d
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], fc=shade(c, 1.35), ec=shade(c, 0.6), lw=0.6, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=shade(c, 0.75), ec=shade(c, 0.6), lw=0.6, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=shade(c, 1.15), ec=shade(c, 0.6), lw=0.6, zorder=z))


def panel(ax, x, y, w, h, c, z=1):
    dx, dy = DX, DY
    ax.add_patch(Polygon([(x + 0.1, y - 0.1), (x + w + 0.1, y - 0.1), (x + w + dx + 0.1, y + dy - 0.1), (x + w + dx + 0.1, y + h + dy - 0.1), (x + w + 0.1, y + h - 0.1)], closed=True, fc="black", alpha=0.10, lw=0, zorder=z - 0.5))
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], fc=shade(c, 1.15), ec=shade(c, 0.55), lw=0.6, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=shade(c, 0.75), ec=shade(c, 0.55), lw=0.6, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=shade(c, 1.78), ec=shade(c, 0.55), lw=0.6, zorder=z))
    ax.add_patch(Rectangle((x, y + h - 0.55), w, 0.55, fc=shade(c, 0.8), ec=shade(c, 0.55), lw=0.6, zorder=z + 0.1))


def cylinder(ax, x, y, w, h, c, z=3):
    for k in range(3):
        yy = y + k * h / 3
        ax.add_patch(Rectangle((x, yy), w, h / 3 * 0.85, fc=shade(c, 1.0 - 0.06 * k), ec=shade(c, 0.55), lw=0.5, zorder=z))
        ax.add_patch(Ellipse((x + w / 2, yy + h / 3 * 0.85), w, w * 0.32, fc=shade(c, 1.3), ec=shade(c, 0.55), lw=0.5, zorder=z + 0.1))
        ax.add_patch(Ellipse((x + w / 2, yy), w, w * 0.32, fc=shade(c, 0.85), ec=shade(c, 0.55), lw=0.5, zorder=z - 0.1))


def person(ax, x, y, s, c, z=4):
    ax.add_patch(Circle((x, y + s * 0.55), s * 0.22, fc=c, ec="white", lw=0.4, zorder=z))
    ax.add_patch(Ellipse((x, y + s * 0.12), s * 0.62, s * 0.5, fc=c, ec="white", lw=0.4, zorder=z - 0.1))


def wave(ax, x, y, w, h, c, seed=0, z=4, n=90):
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    env = np.sin(np.pi * t) ** 0.6
    ax.plot(x + w * t, y + h / 2 * env * np.sin(2 * np.pi * 9 * t + r.uniform(0, 3)) * r.uniform(0.6, 1, n), color=c, lw=0.8, zorder=z)


def layers(ax, x, y, c, n=4, z=4):
    w, h = 0.26, 0.28
    for k in range(n):
        off = k * 0.09
        ax.add_patch(Polygon([(x + off, y + off * 0.8), (x + w + off, y + off * 0.8), (x + w + off + 0.18, y + h + off * 0.8), (x + off + 0.18, y + h + off * 0.8)],
                             fc=shade(c, 1.4 - 0.12 * k), ec=shade(c, 0.55), lw=0.5, zorder=z + k))


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color="#4D4D4D", lw=1.4, zorder=2, shrinkA=0, shrinkB=0))


def txt(ax, x, y, s, bold=False, **kw):
    ax.text(x, y, s, fontsize=kw.pop("fs", 7), fontweight="bold" if bold else "normal", color=kw.pop("color", INK), zorder=10, **kw)


W_UNITS, H_UNITS = 14.4, 8.7
fig = plt.figure(figsize=(7.2, 7.2 * H_UNITS / W_UNITS))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_UNITS)
ax.set_ylim(0, H_UNITS)
ax.axis("off")
C = {"data": "#8C8C8C", "seg": "#56B4E9", "feat": "#009E73", "eval": "#0072B2", "out": "#CC79A7"}
titles = ["Data", "Task mapping", "Representations", "Evaluation", "Clinical outputs"]
keys = ["data", "seg", "feat", "eval", "out"]
bw, bh, by = 2.3, 5.05, 3.05
xs = [0.15 + k * 2.84 for k in range(5)]
for x, t, k in zip(xs, titles, keys):
    panel(ax, x, by, bw, bh, C[k])
    txt(ax, x + 0.12, by + bh - 0.27, t, bold=True, fs=9, color="white", va="center")
for k in range(4):
    arrow(ax, xs[k] + bw + DX + 0.02, by + bh / 2 - 0.2, xs[k + 1] - 0.04, by + bh / 2 - 0.2)
top = by + bh - 0.75

x0 = xs[0]
cylinder(ax, x0 + 0.2, top - 1.5, 0.5, 1.35, "#7F7F7F")
txt(ax, x0 + 0.85, top - 0.2, "PVQD", bold=True, fs=8, va="top")
txt(ax, x0 + 0.85, top - 0.6, "296 speakers\n5 sites", va="top")
for k, cc in enumerate(["#4D4D4D", "#6E6E6E", "#8F8F8F"]):
    person(ax, x0 + 0.45 + k * 0.45, top - 2.35, 0.55, cc)
txt(ax, x0 + 0.22, top - 2.5, "3 expert raters,\nrated twice", va="top")
txt(ax, x0 + 0.22, top - 3.3, "CAPE-V severity", va="center")
ax.add_patch(Rectangle((x0 + 0.22, top - 3.7), 1.85, 0.15, fc="white", ec=INK, lw=0.5, zorder=5))
ax.add_patch(Rectangle((x0 + 0.22, top - 3.7), 1.85 * 0.38, 0.15, fc="#4D4D4D", lw=0, zorder=6))
txt(ax, x0 + 0.22, top - 3.8, "0", ha="center", va="top")
txt(ax, x0 + 2.07, top - 3.8, "100", ha="center", va="top")

x0 = xs[1]
wx, ww = x0 + 0.2, 1.9
ax.add_patch(FancyBboxPatch((wx, top - 1.25), ww, 1.2, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#101820", ec="none", zorder=3))
for a, b, cc, lab, n in [(0.04, 0.22, "#7FD3FF", "/a/", 60), (0.26, 0.42, "#D2B2F0", "/i/", 60), (0.47, 0.97, "#FFE08A", "sentences", 120)]:
    ax.add_patch(Rectangle((wx + ww * a, top - 1.2), ww * (b - a), 1.1, fc=cc, alpha=0.22, lw=0, zorder=4))
    wave(ax, wx + ww * a, top - 0.65, ww * (b - a), 0.9, cc, seed=int(a * 100) + 1, z=5, n=n)
    txt(ax, wx + ww * (a + b) / 2, top - 1.4, lab, ha="center", va="top")
txt(ax, x0 + 0.2, top - 2.05, "Stationarity and\nformant rules,\nverified by ear", va="top")
txt(ax, x0 + 0.2, top - 3.15, "Inputs: whole,\nsentences, /a/", va="top")

x0 = xs[2]
for yy, t, s, cc, kind in [(top - 0.6, "Clinical", "AVQI-3, CPPS", "#E69F00", "box"),
                           (top - 1.75, "Handcrafted", "eGeMAPS (88)", "#009E73", "box"),
                           (top - 2.9, "Foundation", "WavLM,\nHuBERT,\nWhisper", "#0072B2", "layers")]:
    if kind == "layers":
        layers(ax, x0 + 0.1, yy - 0.05, cc)
    else:
        small_box(ax, x0 + 0.18, yy - 0.05, 0.42, 0.42, cc)
    txt(ax, x0 + 0.85, yy + 0.55, t, bold=True, va="top")
    txt(ax, x0 + 0.85, yy + 0.22, s, va="top")

x0 = xs[3]
txt(ax, x0 + 0.15, top, "Random 5×5 CV", bold=True, va="top")
for i in range(5):
    for j in range(5):
        ax.add_patch(Rectangle((x0 + 0.17 + j * 0.19, top - 1.15 + i * 0.15), 0.16, 0.12, fc="#0072B2" if i == j else "#BFD7EA", lw=0, zorder=5))
txt(ax, x0 + 1.25, top - 0.78, "speaker-\ndisjoint", va="center")
txt(ax, x0 + 0.15, top - 1.38, "Leave-one-site-out", bold=True, va="top")
for k, s in enumerate(["BL", "LA", "NYU", "PT", "SJ"]):
    held = s == "PT"
    ax.add_patch(FancyBboxPatch((x0 + 0.12 + k * 0.43, top - 2.2), 0.39, 0.38, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="white" if held else "#BFD7EA", ec="#0072B2", lw=1.1 if held else 0.4, ls="--" if held else "-", zorder=5))
    txt(ax, x0 + 0.315 + k * 0.43, top - 2.01, s, ha="center", va="center")
txt(ax, x0 + 0.15, top - 2.45, "Train clean,\ntest degraded", bold=True, va="top")
gx, gy = x0 + 0.25, top - 3.45
r = np.random.default_rng(3)
ax.plot(gx + np.linspace(0, 0.38, 30), gy + 0.12 * r.standard_normal(30), color="#E69F00", lw=0.7, zorder=6)
for k in range(3):
    ax.add_patch(Arc((gx + 0.58, gy), 0.12 + k * 0.16, 0.22 + k * 0.2, theta1=-60, theta2=60, color="#E69F00", lw=0.8, zorder=6))
ax.add_patch(FancyBboxPatch((gx + 1.0, gy - 0.25), 0.26, 0.5, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#E69F00", ec="none", zorder=6))
ax.add_patch(Rectangle((gx + 1.04, gy - 0.17), 0.18, 0.34, fc="white", lw=0, zorder=7))
for k in range(3):
    ax.add_patch(Rectangle((gx + 1.45 + k * 0.13, gy - 0.18 + 0.06 * k), 0.1, 0.32 - 0.06 * k, fc="#E69F00", lw=0, zorder=6))
txt(ax, x0 + 0.15, top - 3.85, "noise, reverb,\nphone, VoIP", va="top")

x0 = xs[4]
bx, byy = x0 + 0.18, top - 1.0
ax.add_patch(Rectangle((bx, byy), 0.8, 0.85, fc="white", ec="#999999", lw=0.5, zorder=4))
r = np.random.default_rng(5)
ax.scatter(bx + 0.07 + 0.66 * r.random(16), byy + 0.42 + 0.15 * r.standard_normal(16), s=3, color="#B04F8E", zorder=6)
for yy_, ls in [(0.42, "-"), (0.15, "--"), (0.69, "--")]:
    ax.plot([bx + 0.04, bx + 0.76], [byy + yy_] * 2, color=INK, lw=0.6, ls=ls, zorder=6)
txt(ax, bx + 0.95, byy + 0.75, "Agreement\nand bias", bold=True, va="top")
ax.plot([bx + 0.08, bx + 0.72], [top - 1.6, top - 1.6], color="#B04F8E", lw=3, solid_capstyle="round", zorder=6)
ax.scatter([bx + 0.4], [top - 1.6], s=14, color=INK, zorder=7)
txt(ax, bx + 0.95, top - 1.38, "Conformal\ninterval", bold=True, va="top")
for k in range(2):
    person(ax, bx + 0.2 + k * 0.4, top - 2.75, 0.5, "#6E6E6E")
txt(ax, bx + 0.95, top - 2.25, "vs. single\nexpert", bold=True, va="top")
txt(ax, bx, top - 3.3, "Site-shortcut\nprobe", bold=True, va="top")
for k in range(5):
    ax.add_patch(Rectangle((bx + 1.3 + k * 0.15, top - 3.78), 0.11, 0.12 + (0.33 if k == 3 else 0.04 * k), fc="#B04F8E" if k == 3 else "#E6C3DA", lw=0, zorder=6))

ax.add_patch(FancyBboxPatch((0.2, 0.3), 13.75, 2.15, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F4F4F4", ec="#BBBBBB", lw=0.6, zorder=1))
txt(ax, 0.45, 2.2, "Questions addressed", bold=True, fs=9, va="top")
qs = [("Q1", "Do foundation-model estimates agree\nwith the expert panel more closely\nthan AVQI-3 and a single expert?"),
      ("Q2", "Do the gains hold on an unseen\nclinical site, and does the input\n(whole recording or sentences) matter?"),
      ("Q3", "Do severity scores stay calibrated\non noisy, phone and telehealth\naudio?")]
for k, (q, t) in enumerate(qs):
    xq = 0.45 + k * 4.6
    ax.add_patch(Circle((xq + 0.25, 1.15), 0.26, fc="#0072B2", ec="none", zorder=5))
    txt(ax, xq + 0.25, 1.15, q, bold=True, color="white", ha="center", va="center")
    txt(ax, xq + 0.65, 1.15, t, va="center")
fig.savefig(os.path.join(OUTDIR, "fig1_framework.png"), dpi=DPI, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("Saved", os.path.join(OUTDIR, "fig1_framework.png"))
