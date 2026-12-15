"""Figure 1: 3D-style study framework.

Writes figures/fig1_framework.svg and, if Playwright with Chromium is installed,
renders figures/fig1_framework.png at 7200 x 4401 px (1000 dpi at 7.2 in).
Fonts: Inter is used when installed, otherwise DejaVu Sans or Arial.
"""
import math, os, random, sys

W, H = 1600, 978
out = []
add = out.append

FONT = "Inter, 'DejaVu Sans', Arial, sans-serif"
INK = "#1d2430"
MUTED = "#4a5566"

# stage palette: (main, light, dark)
PAL = {
    1: ("#2f6db5", "#dce8f7", "#1f4c80"),
    2: ("#13897c", "#d6f0ec", "#0c5d54"),
    3: ("#6d4fc0", "#e6defa", "#4b3487"),
    4: ("#d07a12", "#fbe9d2", "#93550a"),
    5: ("#c23b57", "#f8dce2", "#86263b"),
    6: ("#3b4a5e", "#e3e8ef", "#26313f"),
}

def shade(hexc, f):
    """f>0 lighten toward white, f<0 darken toward black."""
    h = hexc.lstrip("#"); r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if f >= 0:
        r, g, b = [int(c + (255 - c) * f) for c in (r, g, b)]
    else:
        r, g, b = [int(c * (1 + f)) for c in (r, g, b)]
    return f"#{r:02x}{g:02x}{b:02x}"

def text(x, y, s, size=22, weight=500, fill=INK, anchor="start", style=""):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}" {style}>{s}</text>')

def poly(pts, fill, stroke="none", sw=0, extra=""):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    add(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" {extra}/>')

# ---------- isometric helpers ----------
C30, S30 = math.cos(math.radians(30)), 0.5
def iso(ox, oy, s, x, y, z):
    return (ox + (x - y) * C30 * s, oy + (x + y) * S30 * s - z * s)

def iso_box(ox, oy, s, x, y, z, dx, dy, dz, col, stroke=None):
    P = lambda a, b, c: iso(ox, oy, s, a, b, c)
    top = [P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
    left = [P(x, y + dy, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
    right = [P(x + dx, y, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x + dx, y, z + dz)]
    st = stroke or shade(col, -0.45)
    poly(left, shade(col, -0.18), st, 1.2)
    poly(right, shade(col, -0.36), st, 1.2)
    poly(top, shade(col, 0.25), st, 1.2)
    return top, left, right

# ---------- 3D card ----------
def card(x, y, w, h, n, title, d=16):
    main, light, dark = PAL[n]
    # ground shadow
    add(f'<ellipse cx="{x + w/2 + 8:.1f}" cy="{y + h + 14:.1f}" rx="{w*0.52:.1f}" ry="12" fill="url(#gshadow)"/>')
    # extrusion (depth) faces
    poly([(x + w, y + 14), (x + w + d, y + 14 - d), (x + w + d, y + h - d), (x + w, y + h)], shade(main, -0.25))
    poly([(x + 14, y), (x + 14 + d, y - d), (x + w + d - 2, y - d), (x + w, y + 2)], shade(main, 0.05))
    # body
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="url(#body{n})" stroke="{shade(main,-0.15)}" stroke-width="1.6" filter="url(#soft)"/>')
    # header band
    add(f'<path d="M{x},{y+14} a14,14 0 0 1 14,-14 h{w-28} a14,14 0 0 1 14,14 v{50} h{-w} z" fill="url(#head{n})"/>')
    add(f'<rect x="{x+10}" y="{y+5}" width="{w-20}" height="10" rx="5" fill="#ffffff" opacity="0.18"/>')
    # numbered sphere badge
    cx, cy = x + 34, y + 33
    add(f'<circle cx="{cx}" cy="{cy+3}" r="19" fill="#000" opacity="0.18"/>')
    add(f'<circle cx="{cx}" cy="{cy}" r="19" fill="url(#sphere)"/>')
    text(cx, cy + 8, str(n), 23, 800, dark, "middle")
    text(x + 62, y + 42, title, 25, 700, "#ffffff")

def chip(x, y, w, s, col, size=21, h=34, weight=600, fill_text=None):
    add(f'<rect x="{x}" y="{y+3}" width="{w}" height="{h}" rx="{h/2}" fill="{shade(col,-0.35)}" opacity="0.35"/>')
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="{shade(col,0.82)}" stroke="{col}" stroke-width="1.4"/>')
    text(x + w / 2, y + h / 2 + size * 0.36, s, size, weight, fill_text or shade(col, -0.35), "middle")

def arrow3d(x1, y, x2, col="#8793a6"):
    # extruded right arrow
    hh, hw = 11, 22
    body = [(x1, y - hh / 2), (x2 - hw, y - hh / 2), (x2 - hw, y - hh), (x2, y), (x2 - hw, y + hh), (x2 - hw, y + hh / 2), (x1, y + hh / 2)]
    poly([(px + 3, py + 4) for px, py in body], "#000", extra='opacity="0.15"')
    poly(body, col)
    poly([(x1, y - hh / 2), (x2 - hw, y - hh / 2), (x2 - hw, y - hh), (x2, y)], shade(col, 0.35))

def person(cx, cy, s, col):
    add(f'<circle cx="{cx}" cy="{cy - 14*s}" r="{9*s}" fill="url(#skin)" stroke="{shade(col,-0.4)}" stroke-width="1"/>')
    add(f'<path d="M{cx-15*s},{cy+14*s} q0,-20 {15*s},-20 q{15*s},0 {15*s},20 z" fill="{col}" stroke="{shade(col,-0.4)}" stroke-width="1"/>')

# =====================================================================
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
defs = ['<defs>',
        '<filter id="soft" x="-10%" y="-10%" width="125%" height="125%"><feDropShadow dx="5" dy="8" stdDeviation="7" flood-color="#1b2433" flood-opacity="0.20"/></filter>',
        '<filter id="softs" x="-20%" y="-20%" width="150%" height="150%"><feDropShadow dx="2" dy="3" stdDeviation="2.5" flood-color="#1b2433" flood-opacity="0.25"/></filter>',
        '<radialGradient id="gshadow"><stop offset="0" stop-color="#2a3344" stop-opacity="0.28"/><stop offset="1" stop-color="#2a3344" stop-opacity="0"/></radialGradient>',
        '<radialGradient id="sphere" cx="0.35" cy="0.3" r="0.75"><stop offset="0" stop-color="#ffffff"/><stop offset="0.55" stop-color="#eef2f8"/><stop offset="1" stop-color="#b9c3d3"/></radialGradient>',
        '<radialGradient id="skin" cx="0.35" cy="0.3" r="0.8"><stop offset="0" stop-color="#ffe2c4"/><stop offset="1" stop-color="#d9a67a"/></radialGradient>',
        '<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f7f9fc"/><stop offset="1" stop-color="#eef2f7"/></linearGradient>',
        '<linearGradient id="mic" x1="0" x2="1"><stop offset="0" stop-color="#5b6678"/><stop offset="0.45" stop-color="#c9d1dd"/><stop offset="1" stop-color="#3c4555"/></linearGradient>',
        '<linearGradient id="screen" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3b82c4"/><stop offset="1" stop-color="#1c3f6e"/></linearGradient>',
        ]
for n, (m, l, d) in PAL.items():
    defs.append(f'<linearGradient id="body{n}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="{l}"/></linearGradient>')
    defs.append(f'<linearGradient id="head{n}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{shade(m,0.18)}"/><stop offset="1" stop-color="{shade(m,-0.15)}"/></linearGradient>')
    defs.append(f'<linearGradient id="tile{n}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="{shade(m,0.78)}"/></linearGradient>')
defs.append('</defs>')
add("".join(defs))
add(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

# faint isometric floor grid
g = []
for k in range(-40, 60):
    x0 = k * 46
    g.append(f'M{x0},{H} L{x0 + H*1.732},0')
    g.append(f'M{x0},0 L{x0 + H*1.732},{H}')
add(f'<path d="{" ".join(g)}" stroke="#dfe5ee" stroke-width="1" opacity="0.55"/>')

CY, CH, CW, GAP = 52, 540, 268, 44
XS = [34 + i * (CW + GAP) for i in range(5)]

# ---------------- card 1: data ----------------
x = XS[0]; card(x, CY, CW, CH, 1, "Clinical data")
hts = {"BL": 4.4, "LA": 5.6, "NYU": 7.0, "PT": 8.4, "SJ": 5.0}
for i, name in enumerate(["BL", "LA", "NYU", "PT", "SJ"]):
    bxo, byo, s = x + 40 + i * 47, CY + 200, 8.2
    top, _, _ = iso_box(bxo, byo, s, 0, 0, 0, 2.9, 2.9, hts[name], "#6f9fd8")
    for wz in range(1, int(hts[name])):
        a = iso(bxo, byo, s, 0.5, 2.9, wz); b = iso(bxo, byo, s, 2.4, 2.9, wz)
        add(f'<line x1="{a[0]:.1f}" y1="{a[1]-3:.1f}" x2="{b[0]:.1f}" y2="{b[1]-3:.1f}" stroke="#eaf2fc" stroke-width="3" stroke-dasharray="4 4"/>')
    # red cross on roof
    tc = iso(bxo, byo, s, 1.45, 1.45, hts[name])
    add(f'<rect x="{tc[0]-6}" y="{tc[1]-2}" width="12" height="4" fill="#d6354e"/><rect x="{tc[0]-2}" y="{tc[1]-6}" width="4" height="12" fill="#d6354e"/>')
    text(bxo, byo + 50, name, 19, 700, PAL[1][2], "middle")
text(x + CW / 2, CY + 288, "296 speakers · 5 clinics", 21, 700, INK, "middle")
# raters
for i, cx in enumerate([x + 44, x + 80, x + 116]):
    person(cx, CY + 338, 1.15, ["#2f6db5", "#4f8fd6", "#1f4c80"][i])
text(x + 142, CY + 332, "3 raters,", 20, 600, INK)
text(x + 142, CY + 356, "rated twice", 20, 600, INK)
# CAPE-V VAS slider
yy = CY + 404
add(f'<rect x="{x+28}" y="{yy}" width="{CW-56}" height="12" rx="6" fill="url(#head1)"/>')
add(f'<rect x="{x+28}" y="{yy}" width="{CW-56}" height="5" rx="2.5" fill="#fff" opacity="0.3"/>')
for t in range(0, 101, 25):
    tx = x + 28 + (CW - 56) * t / 100
    add(f'<line x1="{tx}" y1="{yy+14}" x2="{tx}" y2="{yy+22}" stroke="{MUTED}" stroke-width="1.5"/>')
text(x + 28, yy + 44, "0", 19, 500, MUTED, "middle")
text(x + CW - 28, yy + 44, "100", 19, 500, MUTED, "middle")
mx = x + 28 + (CW - 56) * 0.38
add(f'<path d="M{mx},{yy-4} l-10,-16 h20 z" fill="{PAL[5][0]}" stroke="#fff" stroke-width="1.5" filter="url(#softs)"/>')
text(x + CW / 2, yy + 72, "CAPE-V severity", 22, 700, PAL[1][2], "middle")
text(x + CW / 2, yy + 98, "reference = panel mean", 19, 500, MUTED, "middle")

# ---------------- card 2: task mapping ----------------
x = XS[1]; card(x, CY, CW, CH, 2, "Task mapping")
# microphone
mx, my = x + CW / 2, CY + 112
add(f'<rect x="{mx-16}" y="{my-38}" width="32" height="52" rx="16" fill="url(#mic)" stroke="#2a3140" stroke-width="1.2" filter="url(#softs)"/>')
for k in range(4):
    add(f'<line x1="{mx-12}" y1="{my-28+k*9}" x2="{mx+12}" y2="{my-28+k*9}" stroke="#2a3140" stroke-width="1" opacity="0.5"/>')
add(f'<path d="M{mx-26},{my-2} q0,30 26,30 q26,0 26,-30" fill="none" stroke="#3c4555" stroke-width="3"/>')
add(f'<line x1="{mx}" y1="{my+28}" x2="{mx}" y2="{my+42}" stroke="#3c4555" stroke-width="3"/>')
add(f'<path d="M{mx-18},{my+46} h36" stroke="#3c4555" stroke-width="4" stroke-linecap="round"/>')
# waveform with segments
wy, wx0, wx1 = CY + 222, x + 20, x + CW - 20
segs = [(0.00, 0.26, PAL[1][0], "/a/"), (0.29, 0.47, PAL[4][0], "/i/"), (0.51, 1.00, PAL[2][0], "Sentences")]
for a, b, col, lab in segs:
    xa, xb = wx0 + (wx1 - wx0) * a, wx0 + (wx1 - wx0) * b
    add(f'<rect x="{xa:.1f}" y="{wy-46}" width="{xb-xa:.1f}" height="92" rx="8" fill="{col}" opacity="0.13" stroke="{col}" stroke-width="1.3"/>')
random.seed(4)
pts = []
N = 260
for i in range(N + 1):
    u = i / N; xx = wx0 + (wx1 - wx0) * u
    if u < 0.26: amp = 30 * math.sin(math.pi * u / 0.26) ** 0.3; f = 40
    elif u < 0.29: amp = 2; f = 40
    elif u < 0.47: amp = 26 * math.sin(math.pi * (u - 0.29) / 0.18) ** 0.3; f = 55
    elif u < 0.51: amp = 2; f = 40
    else:
        amp = 34 * abs(math.sin(u * 38)) ** 0.6 * (0.6 + 0.4 * random.random()); f = 70
    pts.append((xx, wy + amp * math.sin(i * f / N * 6.28 * 3.1)))
add('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" fill="none" stroke="{INK}" stroke-width="1.6"/>')
for a, b, col, lab in segs:
    xa, xb = wx0 + (wx1 - wx0) * a, wx0 + (wx1 - wx0) * b
    chip((xa + xb) / 2 - (len(lab) * 11 + 18) / 2, wy + 58, len(lab) * 11 + 18, lab, col, 19, 30, 700)
text(x + CW / 2, CY + 358, "Located by acoustics,", 21, 600, INK, "middle")
text(x + CW / 2, CY + 384, "not by position", 21, 600, INK, "middle")
text(x + CW / 2, CY + 418, "MFCC stability + formants", 19, 500, MUTED, "middle")
chip(x + 22, CY + 448, 106, "16 kHz", PAL[2][0], 19)
chip(x + CW - 134, CY + 448, 112, "22.05 kHz", PAL[2][0], 19)
text(x + CW / 2, CY + 512, "same rates for every site", 19, 500, MUTED, "middle")

# ---------------- card 3: representations ----------------
x = XS[2]; card(x, CY, CW, CH, 3, "Representations")
tiers = [("Foundation models", "#6d4fc0"), ("eGeMAPS (88)", "#8f78d6"), ("AVQI · CPPS", "#b4a5e6")]
ox, oy, s = x + CW / 2, CY + 96, 16
for i, (lab, col) in enumerate(reversed(tiers)):
    z = i * 1.6
    iso_box(ox, oy + 110, s, -4.4, -4.4, z, 8.8, 4.4, 0.9, col)
# neural-network glyph on top plate
top_c = iso(ox, oy + 110, s, -0.0, -2.2, 2 * 1.6 + 0.9)
nodes = [[(-38, -14), (-38, 14)], [(0, -22), (0, 0), (0, 22)], [(38, 0)]]
for L in range(2):
    for a in nodes[L]:
        for b in nodes[L + 1]:
            add(f'<line x1="{top_c[0]+a[0]*0.8:.1f}" y1="{top_c[1]+a[1]*0.45:.1f}" x2="{top_c[0]+b[0]*0.8:.1f}" y2="{top_c[1]+b[1]*0.45:.1f}" stroke="#ffffff" stroke-width="1.6" opacity="0.9"/>')
for L in nodes:
    for a in L:
        add(f'<circle cx="{top_c[0]+a[0]*0.8:.1f}" cy="{top_c[1]+a[1]*0.45:.1f}" r="5" fill="url(#sphere)" stroke="#4b3487" stroke-width="1"/>')
ly = CY + 262
for i, (lab, col) in enumerate(tiers):
    add(f'<rect x="{x+20}" y="{ly+i*40}" width="16" height="16" rx="3" fill="{col}" stroke="{shade(col,-0.4)}"/>')
    text(x + 46, ly + i * 40 + 15, lab, 20, 700 if i == 0 else 600, INK)
text(x + 46, ly + 138, "4 models: WavLM ×2,", 19, 500, MUTED)
text(x + 46, ly + 162, "HuBERT, Whisper", 19, 500, MUTED)
# ridge arrow
add(f'<rect x="{x+20}" y="{CY+448}" width="{CW-40}" height="70" rx="12" fill="#ffffff" stroke="{PAL[3][0]}" stroke-width="1.4" filter="url(#softs)"/>')
# mini regression
bx, by = x + 30, CY + 506
add(f'<line x1="{bx}" y1="{by}" x2="{bx+60}" y2="{by}" stroke="{MUTED}" stroke-width="1.4"/><line x1="{bx}" y1="{by}" x2="{bx}" y2="{by-46}" stroke="{MUTED}" stroke-width="1.4"/>')
for px_, py_ in [(8, 8), (16, 15), (24, 17), (32, 27), (42, 30), (50, 38), (56, 41)]:
    add(f'<circle cx="{bx+px_}" cy="{by-py_}" r="3.2" fill="{PAL[3][0]}"/>')
add(f'<line x1="{bx+2}" y1="{by-4}" x2="{bx+58}" y2="{by-44}" stroke="{PAL[5][0]}" stroke-width="2.2"/>')
text(x + 104, CY + 478, "Ridge model", 20, 700, INK)
text(x + 104, CY + 503, "→ score 0–100", 19, 500, MUTED)

# ---------------- card 4: evaluation ----------------
x = XS[3]; card(x, CY, CW, CH, 4, "Evaluation")
text(x + 22, CY + 96, "Random 5 × 5 folds", 20, 700, INK)
gx0, gy0 = x + 22, CY + 110
for r in range(5):
    for c in range(5):
        col = PAL[4][0] if c == r else "#f4c58f"
        add(f'<rect x="{gx0 + c*45}" y="{gy0 + r*15}" width="40" height="11" rx="3" fill="{col}" stroke="{shade(col,-0.35)}" stroke-width="0.8"/>')
text(x + 22, CY + 222, "Leave-one-site-out", 20, 700, INK)
ox, oy, s = x + 64, CY + 252, 8.5
for i, name in enumerate(["BL", "LA", "NYU", "PT", "SJ"]):
    held = (name == "PT")
    col = PAL[5][0] if held else "#f0b56a"
    iso_box(ox + i * 37, oy + (12 if held else 0), s, 0, 0, 0, 2.6, 2.6, 2.6 + (0.8 if held else 0), col)
text(x + CW / 2, CY + 334, "unseen clinic held out", 19, 500, MUTED, "middle")
# site probe magnifier
add(f'<circle cx="{x+52}" cy="{CY+394}" r="26" fill="#ffffff" stroke="{PAL[4][2]}" stroke-width="5" filter="url(#softs)"/>')
add(f'<circle cx="{x+46}" cy="{CY+388}" r="9" fill="#fff" opacity="0.8"/>')
add(f'<line x1="{x+71}" y1="{CY+413}" x2="{x+92}" y2="{CY+434}" stroke="{PAL[4][2]}" stroke-width="9" stroke-linecap="round"/>')
text(x + 52, CY + 401, "?", 22, 800, PAL[4][2], "middle")
text(x + 104, CY + 388, "Site probe:", 20, 700, INK)
text(x + 104, CY + 412, "which clinic?", 19, 500, MUTED)
add(f'<rect x="{x+20}" y="{CY+452}" width="{CW-40}" height="66" rx="12" fill="{PAL[4][1]}" stroke="{PAL[4][0]}" stroke-width="1.4"/>')
text(x + CW / 2, CY + 480, "8 recording", 20, 700, PAL[4][2], "middle")
text(x + CW / 2, CY + 505, "conditions ↓", 20, 700, PAL[4][2], "middle")

# ---------------- card 5: outputs ----------------
x = XS[4]; card(x, CY, CW, CH, 5, "Outputs")
# Bland-Altman mini
bx, by, bw, bh = x + 22, CY + 82, 104, 92
add(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#c9d1dd" filter="url(#softs)"/>')
add(f'<line x1="{bx+8}" y1="{by+bh/2}" x2="{bx+bw-8}" y2="{by+bh/2}" stroke="{PAL[5][0]}" stroke-width="2"/>')
for dy in (-28, 28):
    add(f'<line x1="{bx+8}" y1="{by+bh/2+dy}" x2="{bx+bw-8}" y2="{by+bh/2+dy}" stroke="{PAL[5][0]}" stroke-width="1.4" stroke-dasharray="5 4"/>')
random.seed(2)
for _ in range(26):
    add(f'<circle cx="{bx+12+random.random()*(bw-24):.1f}" cy="{by+bh/2+random.gauss(0,11):.1f}" r="2.6" fill="{PAL[1][0]}" opacity="0.8"/>')

# conformal intervals mini
cx0, cy0 = x + 142, CY + 82
add(f'<rect x="{cx0}" y="{cy0}" width="104" height="92" rx="8" fill="#ffffff" stroke="#c9d1dd" filter="url(#softs)"/>')
for i, (c, hw) in enumerate([(30, 16), (52, 18), (40, 14), (68, 17)]):
    yy = cy0 + 16 + i * 20
    add(f'<line x1="{cx0+c-hw}" y1="{yy}" x2="{cx0+c+hw}" y2="{yy}" stroke="{PAL[3][0]}" stroke-width="5" stroke-linecap="round" opacity="0.55"/>')
    add(f'<circle cx="{cx0+c}" cy="{yy}" r="4.5" fill="{PAL[3][2]}"/>')
text(x + CW / 2, cy0 + 120, "Bias plots · 90% intervals", 19, 600, INK, "middle")
# metrics chips
chip(x + 20, CY + 236, 72, "MAE", PAL[5][0], 19, 34)
chip(x + 98, CY + 236, 72, "CCC", PAL[5][0], 19, 34)
chip(x + 176, CY + 236, 72, "Bias", PAL[5][0], 19, 34)
text(x + CW / 2, CY + 300, "agreement, not only r", 19, 500, MUTED, "middle")
# model vs single expert scale
add(f'<rect x="{x+20}" y="{CY+326}" width="{CW-40}" height="118" rx="12" fill="#ffffff" stroke="#c9d1dd" filter="url(#softs)"/>')
person(x + 62, CY + 382, 1.25, PAL[1][0])
text(x + 62, CY + 428, "expert", 19, 600, MUTED, "middle")
text(x + CW / 2, CY + 388, "vs", 22, 800, PAL[5][2], "middle")
# robot head
rx, ry = x + CW - 66, CY + 372
add(f'<rect x="{rx-20}" y="{ry-18}" width="40" height="34" rx="9" fill="url(#head3)" stroke="{PAL[3][2]}" filter="url(#softs)"/>')
add(f'<circle cx="{rx-8}" cy="{ry-2}" r="5" fill="#fff"/><circle cx="{rx+8}" cy="{ry-2}" r="5" fill="#fff"/>')
add(f'<line x1="{rx}" y1="{ry-18}" x2="{rx}" y2="{ry-28}" stroke="{PAL[3][2]}" stroke-width="2.5"/><circle cx="{rx}" cy="{ry-30}" r="4" fill="{PAL[5][0]}"/>')
add(f'<rect x="{rx-14}" y="{ry+18}" width="28" height="14" rx="4" fill="{PAL[3][0]}"/>')
text(rx, CY + 428, "model", 19, 600, MUTED, "middle")
text(x + CW / 2, CY + 480, "Fair comparison with", 20, 600, INK, "middle")
text(x + CW / 2, CY + 505, "a single expert", 20, 600, INK, "middle")

# arrows between cards
for i in range(4):
    arrow3d(XS[i] + CW + 18, CY + CH / 2, XS[i + 1] - 4, "#7d8aa0")

# ---------------- bottom band: degradations ----------------
BY, BH = 650, 300
bx0, bw0 = 34, 1046
main = PAL[4][0]
d = 14
poly([(bx0 + bw0, BY + 14), (bx0 + bw0 + d, BY + 14 - d), (bx0 + bw0 + d, BY + BH - d), (bx0 + bw0, BY + BH)], shade(main, -0.25))
poly([(bx0 + 14, BY), (bx0 + 14 + d, BY - d), (bx0 + bw0 + d - 2, BY - d), (bx0 + bw0, BY + 2)], shade(main, 0.05))
add(f'<rect x="{bx0}" y="{BY}" width="{bw0}" height="{BH}" rx="14" fill="url(#body4)" stroke="{shade(main,-0.15)}" stroke-width="1.6" filter="url(#soft)"/>')
add(f'<path d="M{bx0},{BY+14} a14,14 0 0 1 14,-14 h{bw0-28} a14,14 0 0 1 14,14 v40 h{-bw0} z" fill="url(#head4)"/>')
text(bx0 + 24, BY + 36, "Remote-recording stress test: trained on clean clinic audio, tested on degraded copies", 22, 700, "#ffffff")
# down arrow from card 4 to band
ax = XS[3] + CW / 2
poly([(ax - 9, CY + CH + 24), (ax + 9, CY + CH + 24), (ax + 9, BY - 40), (ax + 22, BY - 40), (ax, BY - 18), (ax - 22, BY - 40), (ax - 9, BY - 40)], "#7d8aa0")

tiles = ["Clean", "Noise 20 dB", "Noise 10 dB", "Reverb 0.5 s", "Smartphone mic", "Telephone line", "Opus codec", "Telehealth chain"]
TW_, TH_, TG = 118, 178, 9
tx0 = bx0 + 18
for i, lab in enumerate(tiles):
    tx = tx0 + i * (TW_ + TG); ty = BY + 72
    hot = (i == 7)
    col = PAL[5][0] if hot else (PAL[2][0] if i == 0 else PAL[4][0])
    poly([(tx + TW_, ty + 8), (tx + TW_ + 7, ty + 1), (tx + TW_ + 7, ty + TH_ - 7), (tx + TW_, ty + TH_)], shade(col, -0.2))
    poly([(tx + 8, ty), (tx + 15, ty - 7), (tx + TW_ + 7, ty - 7), (tx + TW_, ty)], shade(col, 0.35))
    add(f'<rect x="{tx}" y="{ty}" width="{TW_}" height="{TH_}" rx="9" fill="#ffffff" stroke="{col}" stroke-width="{2.4 if hot else 1.5}"/>')
    icx, icy = tx + TW_ / 2, ty + 70
    # icons
    if i == 0:  # clean sine
        p = " ".join(f"{icx-40+k:.1f},{icy+18*math.sin(k/80*4*math.pi):.1f}" for k in range(0, 81, 2))
        add(f'<polyline points="{p}" fill="none" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
        add(f'<circle cx="{icx+30}" cy="{icy-30}" r="11" fill="{col}"/><path d="M{icx+24},{icy-30} l4,5 l9,-10" stroke="#fff" stroke-width="2.6" fill="none"/>')
    elif i in (1, 2):
        random.seed(i)
        amp = 10 if i == 1 else 20
        p = " ".join(f"{icx-40+k:.1f},{icy+16*math.sin(k/80*4*math.pi)+random.uniform(-amp,amp)*0.6:.1f}" for k in range(0, 81, 2))
        add(f'<polyline points="{p}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round"/>')
        for k in range(14 if i == 2 else 7):
            add(f'<circle cx="{icx+random.uniform(-44,44):.1f}" cy="{icy+random.uniform(-34,34):.1f}" r="2.2" fill="{shade(col,-0.3)}" opacity="0.7"/>')
    elif i == 3:  # room with echoes
        iso_box(icx - 6, icy + 6, 7, -3, -3, 0, 6, 6, 4.2, "#f3c28a")
        for r_ in (14, 24, 34):
            add(f'<path d="M{icx-6+r_*0.0},{icy-r_*0.2-14} a{r_},{r_*0.7} 0 0 1 {r_},{r_*0.7}" fill="none" stroke="{shade(col,-0.3)}" stroke-width="2.4" opacity="{1-r_/48:.2f}"/>')
    elif i == 4:  # smartphone
        add(f'<rect x="{icx-21}" y="{icy-38}" width="42" height="76" rx="8" fill="#2a3140" filter="url(#softs)"/>')
        add(f'<rect x="{icx-17}" y="{icy-30}" width="34" height="58" rx="3" fill="url(#screen)"/>')
        add(f'<rect x="{icx-6}" y="{icy-35}" width="12" height="2.5" rx="1" fill="#8892a3"/>')
        p = " ".join(f"{icx-13+k:.1f},{icy+10*math.sin(k/26*3*math.pi):.1f}" for k in range(0, 27, 1))
        add(f'<polyline points="{p}" fill="none" stroke="#ffffff" stroke-width="2"/>')
    elif i == 5:  # telephone handset
        add(f'<path d="M{icx-34},{icy-14} q0,-22 34,-22 q34,0 34,22 l-14,10 q-6,-12 -20,-12 q-14,0 -20,12 z" fill="{col}" stroke="{shade(col,-0.4)}" stroke-width="1.4" filter="url(#softs)"/>')
        add(f'<rect x="{icx-30}" y="{icy+2}" width="60" height="34" rx="8" fill="{shade(col,-0.1)}" stroke="{shade(col,-0.4)}" filter="url(#softs)"/>')
        for r in range(2):
            for c in range(3):
                add(f'<circle cx="{icx-16+c*16}" cy="{icy+12+r*13}" r="3.5" fill="#fff"/>')
    elif i == 6:  # codec: bits in a cloud
        add(f'<path d="M{icx-34},{icy+14} a16,16 0 0 1 4,-30 a20,20 0 0 1 36,-8 a16,16 0 0 1 28,14 a14,14 0 0 1 -4,24 z" fill="{shade(col,0.75)}" stroke="{col}" stroke-width="2" filter="url(#softs)"/>')
        text(icx, icy + 7, "0110", 17, 800, shade(col, -0.35), "middle", 'font-family="DejaVu Sans Mono"')
        for k in range(5):
            add(f'<rect x="{icx-30+k*13}" y="{icy+24}" width="9" height="{6+ (k%3)*5}" fill="{col}" opacity="0.7"/>')
    elif i == 7:  # laptop video call
        add(f'<rect x="{icx-36}" y="{icy-34}" width="72" height="48" rx="5" fill="#2a3140" filter="url(#softs)"/>')
        add(f'<rect x="{icx-32}" y="{icy-30}" width="64" height="40" rx="2" fill="url(#screen)"/>')
        add(f'<path d="M{icx-44},{icy+16} h88 l-6,8 h-76 z" fill="#8a94a5"/>')
        person(icx, icy - 2, 0.85, "#f4f7fb")
        add(f'<circle cx="{icx+26}" cy="{icy-24}" r="3" fill="{PAL[5][0]}"/>')
    # label (wrap to two lines)
    words = lab.split(" ")
    if len(words) == 1: lines = [lab]
    else: lines = [words[0], " ".join(words[1:])]
    for k, ln in enumerate(lines):
        text(icx, ty + 132 + k * 24, ln, 19, 700 if hot else 600, shade(col, -0.35) if hot else INK, "middle")
text(bx0 + bw0 / 2, BY + BH - 18, "Telehealth chain = smartphone mic + 0.3-s reverberation + 20-dB noise + Opus 16 kbit/s", 19, 500, MUTED, "middle")

# ---------------- bottom right: study questions ----------------
qx, qw = 1112, 454
main = PAL[6][0]
poly([(qx + qw, BY + 14), (qx + qw + d, BY + 14 - d), (qx + qw + d, BY + BH - d), (qx + qw, BY + BH)], shade(main, -0.25))
poly([(qx + 14, BY), (qx + 14 + d, BY - d), (qx + qw + d - 2, BY - d), (qx + qw, BY + 2)], shade(main, 0.15))
add(f'<rect x="{qx}" y="{BY}" width="{qw}" height="{BH}" rx="14" fill="url(#body6)" stroke="{shade(main,-0.15)}" stroke-width="1.6" filter="url(#soft)"/>')
add(f'<path d="M{qx},{BY+14} a14,14 0 0 1 14,-14 h{qw-28} a14,14 0 0 1 14,14 v40 h{-qw} z" fill="url(#head6)"/>')
text(qx + 24, BY + 36, "Three study questions", 22, 700, "#ffffff")
QS = [("Q1", "Do models beat AVQI, CPPS", "and a single expert?", PAL[1][0]),
      ("Q2", "Do the gains hold at", "an unseen clinic?", PAL[4][0]),
      ("Q3", "Do estimates stay calibrated", "on remote audio?", PAL[5][0])]
for i, (q, l1, l2, col) in enumerate(QS):
    yy = BY + 74 + i * 72
    add(f'<circle cx="{qx+44}" cy="{yy+24}" r="24" fill="{col}" filter="url(#softs)"/>')
    add(f'<circle cx="{qx+38}" cy="{yy+16}" r="9" fill="#fff" opacity="0.25"/>')
    text(qx + 44, yy + 31, q, 19, 800, "#ffffff", "middle")
    text(qx + 82, yy + 19, l1, 20, 600, INK)
    text(qx + 82, yy + 44, l2, 20, 600, INK)

add("</svg>")

svg = "\n".join(out)
here = os.path.dirname(os.path.abspath(__file__))
figdir = os.environ.get("FIG_OUT", os.path.join(here, "..", "figures"))
os.makedirs(figdir, exist_ok=True)
svg_path = os.path.join(figdir, "fig1_framework.svg")
open(svg_path, "w", encoding="utf-8").write(svg)
print("wrote", svg_path)

# Raster copy for the manuscript: 7200 px wide (1000 dpi at 7.2 in), rendered by headless Chromium.
try:
    import asyncio
    from playwright.async_api import async_playwright
except ImportError:
    print("playwright not installed: open the SVG in a browser or run `pip install playwright && playwright install chromium`")
    sys.exit(0)

html = ('<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;padding:0;background:#fff}'
        'svg{display:block}</style></head><body>' + svg + '</body></html>')
html_path = os.path.join(figdir, "_fig1_tmp.html")
open(html_path, "w", encoding="utf-8").write(html)

async def _render(png):
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": W, "height": H}, device_scale_factor=4.5)
        await pg.goto("file://" + os.path.abspath(html_path))
        await pg.wait_for_timeout(300)
        await pg.screenshot(path=png)
        await b.close()

png_path = os.path.join(figdir, "fig1_framework.png")
asyncio.run(_render(png_path))
os.remove(html_path)
try:
    from PIL import Image
    im = Image.open(png_path); im.save(png_path, dpi=(1000, 1000))
except ImportError:
    pass
print("wrote", png_path)
