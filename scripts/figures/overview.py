import html
import json
import math

from stair_qksd.store import DATA, FIGURES

a = json.loads((DATA / "overview" / "example.json").read_text())
MOL = a["formula"].translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
OUT = FIGURES / "fig1_overview2026.svg"
W, H = 1500, 1130

NAVY, BLUE, CHEM = "#17364f", "#286f9f", "#e4e8eb"
RUST, GRAY, MID = "#a6532b", "#5f707b", "#aebbc3"
LIGHT, GRID, WHITE = "#f3f5f6", "#d7dfe4", "#ffffff"
JK, JKD = "#d5dbe0", "#6f7d88"
SLATE = "#58738b"


def esc(s):
    return html.escape(str(s), quote=True)


def T(x, y, s, cls="body", anchor="start", extra=""):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


def lines(x, y, rows, cls="note", anchor="start", lead=27):
    t = "".join(f'<tspan x="{x}" dy="{0 if i == 0 else lead}">{esc(r)}</tspan>' for i, r in enumerate(rows))
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{t}</text>'


def panel(x, y, w, h, tag, title):
    return (f'<rect class="panel" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>'
            f'<circle cx="{x+30}" cy="{y+31}" r="17" fill="{NAVY}"/>'
            f'<text x="{x+30}" y="{y+38}" text-anchor="middle" class="badge">{tag}</text>'
            + T(x + 58, y + 40, title, "ptitle"))


def arrow(x1, y1, x2, y2):
    return f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{GRAY}" stroke-width="3" fill="none" marker-end="url(#tip-gray)"/>'


A = (20, 20, 620, 340)
B = (680, 20, 810, 340)
J = (20, 390, 740, 330)
C = (790, 390, 690, 330)
D = (20, 750, 910, 360)
E = (930, 750, 520, 360)
out = [panel(20, 20, 1460, 340, "a", "Thresholding with an overlap-bound cutoff misses noise in H"),
       panel(*J, "b", "STAIR's error bars come from the same data"),
       panel(*C, "c", "Rank increases adaptively, step by step"),
       panel(20, 750, 1460, 360, "d", "STAIR stops before the noisy eigenvector"),
       f'<line x1="690" y1="70" x2="690" y2="335" stroke="#a9b6bf" stroke-width="1.6"/>',
       f'<line x1="925" y1="800" x2="925" y2="1090" stroke="#a9b6bf" stroke-width="1.6"/>',
       arrow(390, 362, 390, 386),
       arrow(762, 555, 786, 555), arrow(1135, 722, 1135, 746)]

x0, y0 = A[0], A[1]
lam = a["lam"]; NV = len(lam); rl, rs = a["rank_overlap_bound"], a["rank_STAIR"]
out.append(T(x0 + 310, y0 + 80, "noisy generalized eigenvalue problem", "sub", "middle"))
out.append(f'<text x="{x0+310}" y="{y0+122}" text-anchor="middle" class="eq">'
           f'<tspan font-weight="bold">H</tspan>c = E<tspan font-weight="bold">S</tspan>c</text>')
BX = lambda i: x0 + 310 + 58*(i - (NV - 1)/2)
for i, l in enumerate(lam):
    xx = BX(i)
    kept = i < rl
    col = SLATE if kept else RUST
    if l > 0:
        h_ = 14 + (math.log10(l) + 3.5)*16
        op = 0.95 - 0.68*i/max(rl - 1, 1) if kept else 0.30 + 0.1*(i - rl)
        out.append(f'<line x1="{xx}" y1="{y0+232}" x2="{xx}" y2="{y0+232-h_:.1f}" stroke="{col}" stroke-opacity="{op:.2f}" stroke-width="13" stroke-linecap="round"/>')
    else:
        out.append(f'<rect x="{xx-6.5}" y="{y0+220}" width="13" height="12" rx="6" fill="none" stroke="{RUST}" stroke-width="1.6"/>')
    out.append(T(xx, y0 + 260, i + 1, "tick", "middle"))
xc = (BX(rl - 1) + BX(rl))/2
out.append(f'<line x1="{xc}" y1="{y0+152}" x2="{xc}" y2="{y0+242}" stroke="{RUST}" stroke-width="3" stroke-dasharray="8 6"/>')
out.append(T(xc + 8, y0 + 160, "overlap-bound cutoff", "note-rust"))
out.append(f'<path d="M {BX(0)-22} {y0+270} H {BX(NV-1)+26}" stroke="{GRAY}" stroke-width="2" marker-end="url(#tip-gray)"/>')
out.append(T(BX(0) - 30, y0 + 278, "strong", "note-it", "end"))
out.append(T(BX(NV - 1) + 34, y0 + 278, "weak", "note-it", "start"))
out.append(T(x0 + 310, y0 + 300, "overlap eigenvectors", "axis", "middle"))
out.append(T(x0 + 310, y0 + 328, "too few miss the ground state, too many amplify noise", "callout", "middle"))

n = NV
hl = rl - 1
sdiag = [0.95 - 0.8*i/max(rl - 1, 1) for i in range(rl)] + [-0.2 - 0.12*k for k in range(n - rl)]
S = [[sdiag[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
Hm = [[0.10 + 0.20*abs(math.sin((i + 1)*(j + 1))) + (0.18 if i == j else 0.0) for j in range(n)] for i in range(n)]
for (i, j), v in {(hl, hl): -0.92, (0, hl): -0.68, (1, hl): -0.5, (2, hl): -0.6, (hl + 2, hl): -0.4,
                  (n - 1, n - 1): -0.42, (2, 6): -0.38, (5, 5): -0.35}.items():
    Hm[i][j] = v; Hm[j][i] = v


def matrix(x, y, size, vals, kept, hl=None, mode="lines"):
    c = size/n
    p = []
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            op = 0.0 if abs(v) < 1e-12 else 0.05 + 0.72*min(1.0, abs(v))
            p.append(f'<rect x="{x+j*c:.1f}" y="{y+i*c:.1f}" width="{c:.1f}" height="{c:.1f}" fill="{NAVY if v >= 0 else RUST}" fill-opacity="{op:.2f}" stroke="{GRID}" stroke-width="0.7"/>')
    k = kept*c
    if mode == "lines":
        p.append(f'<path d="M {x+(kept-1)*c:.1f} {y} V {y+size} M {x} {y+(kept-1)*c:.1f} H {x+size}" stroke="{NAVY}" stroke-opacity="0.55" stroke-width="1.6"/>')
        p.append(f'<path d="M {x+k:.1f} {y} V {y+size} M {x} {y+k:.1f} H {x+size}" stroke="{SLATE}" stroke-width="2.6"/>')
    else:
        p.append(f'<rect x="{x}" y="{y}" width="{k:.1f}" height="{k:.1f}" fill="none" stroke="{SLATE}" stroke-width="2.6"/>')
    if hl is not None:
        p.append(f'<rect x="{x+hl*c:.1f}" y="{y}" width="{c:.1f}" height="{size}" fill="none" stroke="{RUST}" stroke-width="2.6"/>')
        p.append(f'<rect x="{x}" y="{y+hl*c:.1f}" width="{size}" height="{c:.1f}" fill="none" stroke="{RUST}" stroke-width="2.6"/>')
    p.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="none" stroke="{NAVY}" stroke-width="1.7"/>')
    return "".join(p)


bx, by = B[0], B[1]
out.append(matrix(bx + 60, by + 72, 156, S, rl))
out.append(matrix(bx + 594, by + 72, 156, Hm, rl, hl=hl, mode="box"))
yrow = by + 72 + (hl + 0.5)*156/n
out.append(f'<path d="M {bx+224} {yrow:.1f} H {bx+586}" stroke="{GRAY}" stroke-width="2" stroke-dasharray="5 5"/>')
out.append(lines(bx + 234, yrow - 40, [f"eigenvector {rl} is", "kept by the cutoff"], "note-slate", "start", 27))
out.append(lines(bx + 578, yrow + 33, ["same eigenvector", "is noisy in H"], "note-rust", "end", 27))
out.append(T(bx + 138, by + 266, "overlap matrix S", "label", "middle"))
out.append(T(bx + 672, by + 266, "Hamiltonian matrix H", "label", "middle"))
out.append(T(1085, y0 + 328, "An overlap-bound cutoff tests S only. STAIR tests the energy.", "callout", "middle"))

c0 = J[1] + 20
lx0 = 48
NB = 6
rows = [(c0 + 84, None), (c0 + 154, 0), (c0 + 185, 1), (c0 + 216, 2), (c0 + 282, NB - 1)]
out.append(T(152, c0 + 60, "quantum data in B batches", "small", "middle"))
out.append(T(344, c0 + 60, "average", "small", "middle"))
out.append(T(426, c0 + 60, "solve", "small", "middle"))
for yy, gap in rows:
    for b_ in range(NB):
        bx_ = lx0 + 36*b_
        if b_ == gap:
            out.append(f'<rect x="{bx_+1}" y="{yy-11}" width="26" height="22" rx="3" fill="{WHITE}" stroke="{NAVY}" stroke-width="2" stroke-dasharray="4 3"/>')
            out.append(f'<path d="M {bx_+8} {yy-6} L {bx_+20} {yy+6} M {bx_+20} {yy-6} L {bx_+8} {yy+6}" stroke="{NAVY}" stroke-width="1.8"/>')
        else:
            out.append(f'<rect x="{bx_}" y="{yy-12}" width="28" height="24" rx="3" fill="{NAVY if gap is None else JKD}" fill-opacity="{0.85 if gap is None else 0.75}"/>')
    out.append(f'<path d="M 276 {yy} H 306" stroke="{GRAY}" stroke-width="2" marker-end="url(#tip-gray)"/>')
    for m_, lab in enumerate(("S", "H")):
        mx = 316 + m_*31
        out.append(f'<rect x="{mx}" y="{yy-12}" width="25" height="24" fill="{WHITE}" stroke="{NAVY if gap is None else JKD}" stroke-width="1.4"/>')
        out.append(f'<text x="{mx+12.5}" y="{yy+6}" text-anchor="middle" class="mini-m">{lab}</text>')
    out.append(f'<path d="M 380 {yy} H 410" stroke="{GRAY}" stroke-width="2" marker-end="url(#tip-gray)"/>')
    out.append(f'<circle cx="426" cy="{yy}" r="6.5" fill="{NAVY if gap is None else JK}" stroke="{NAVY if gap is None else JKD}" stroke-width="1.4"/>')
out.append(f'<line x1="44" y1="{c0+110}" x2="500" y2="{c0+110}" stroke="{MID}" stroke-width="1.3" stroke-dasharray="5 4"/>')
out.append(T(152, c0 + 134, "leave one batch out", "small", "middle"))
out.append(T(152, c0 + 254, "⋮", "note", "middle"))
out.append(T(426, c0 + 254, "⋮", "note", "middle"))
dc, ax_y = 612, c0 + 224
out.append(f'<path d="M 440 {c0+84} H {dc} V {ax_y-66}" stroke="{NAVY}" stroke-width="2" fill="none" marker-end="url(#tip-navy)"/>')
out.append(T(dc - 20, c0 + 72, "energy from all batches", "small-strong", "middle"))
out.append(f'<path d="M 444 {c0+142} Q 456 {c0+142} 456 {c0+160} V {c0+208} Q 456 {c0+218} 466 {c0+218} Q 456 {c0+218} 456 {c0+228} V {c0+276} Q 456 {c0+294} 444 {c0+294}" stroke="{GRAY}" stroke-width="1.8" fill="none"/>')
out.append(arrow(472, c0 + 218, 504, c0 + 218))
out.append(f'<line x1="{dc-95}" y1="{ax_y}" x2="{dc+95}" y2="{ax_y}" stroke="{GRAY}" stroke-width="1.6"/>')
pts = [(-0.9, 14), (-0.7, 41), (-0.55, 30), (-0.38, 12), (-0.18, 38), (-0.05, 20), (0.12, 11), (0.22, 32),
       (0.38, 17), (0.52, 40), (0.66, 13), (0.8, 27)]
for o, h in pts:
    out.append(f'<circle cx="{dc+o*62:.1f}" cy="{ax_y-h}" r="6.5" fill="{JK}" stroke="{JKD}" stroke-width="1.4"/>')
out.append(f'<line x1="{dc}" y1="{ax_y-58}" x2="{dc}" y2="{ax_y+10}" stroke="{NAVY}" stroke-width="3"/>')
out.append(f'<path d="M {dc-62} {ax_y+20} V {ax_y+30} H {dc+62} V {ax_y+20}" stroke="{JKD}" stroke-width="2.6" fill="none"/>')
out.append(T(dc, ax_y + 62, "jackknife error bar", "small-strong", "middle"))
cy = C[1] + 6



NR = len(a["x"])
marked = set(a["marked"]); moves = {(m[0], m[1]): m[2] for m in a["moves"]}
SP = 80 if NR <= 7 else 70
XS = [860 + SP*k for k in range(NR)]
TW = SP - 26
YE = [cy + 112]
for r in range(2, NR + 1):
    kind = moves.get((r - 1, r))
    YE.append(YE[-1] + (20 if kind == "quiet" else 52 if kind == "resolved" else 42 if r == rl else 10))
BAND = [28 if r == rl else 0 if r > rl else 9 for r in range(1, NR + 1)]
for k in range(NR):
    r = k + 1
    noisy = r == rl
    below = r > rl
    if not below:
        xm, col = XS[k] + TW/2, (RUST if noisy else JKD)
        out.append(f'<path d="M {xm} {YE[k]-BAND[k]} V {YE[k]+BAND[k]} M {xm-6} {YE[k]-BAND[k]} H {xm+6} M {xm-6} {YE[k]+BAND[k]} H {xm+6}" '
                   f'stroke="{col}" stroke-width="2.4" fill="none"/>')
    if r <= rl: out.append(f'<line x1="{XS[k]}" y1="{YE[k]}" x2="{XS[k]+TW}" y2="{YE[k]}" stroke="{MID if r > rs else NAVY}" '
               f'stroke-width="{2.6 if r > rs else 5}" stroke-dasharray="{"7 5" if r > rs else "none"}"/>')
    out.append(T(XS[k] + TW/2, cy + 316, r, "tick", "middle"))
    if r >= 2:
        ok = r in marked
        cls = "mark-ok" if ok else ("mark-no" if noisy else "mark-gray")
        out.append(T(XS[k] + TW/2, cy + 80, "✓" if ok else "✗", cls, "middle"))
out.append(T(XS[-1] + TW + 10, cy + 316, "rank", "note"))
out.append(T(XS[rl - 1] + TW/2, YE[rl - 1] - 38, "noisy", "riser-rust", "middle"))
for (p_, q_), kind in moves.items():
    k = p_ - 1
    xr = XS[k] + TW + 13
    out.append(f'<path d="M {XS[k]+TW} {YE[k]} H {xr} V {YE[q_-1]-3}" fill="none" stroke="{BLUE}" stroke-width="2.8" marker-end="url(#tip-blue)"/>')
    if kind == "quiet":
        out.append(T(xr - 6, YE[k] + 38, kind, "riser-blue", "end"))
    else:
        out.append(T(xr + 8, (YE[k] + YE[q_-1])/2 + 7, kind, "riser-blue"))
out.append(T(XS[rs - 1] + TW/2 - 8, YE[rs - 1] + 40, "STOP", "stop", "middle"))
out.append(T(XS[rs - 1] + TW/2 - 8, YE[rs - 1] + 64, "(no more ✓)", "small", "middle"))
KX, KY = 1182, cy + 128
key = [(0, '<tspan class="mark-k">✓</tspan> <tspan class="key-ink">mark</tspan> if its own energy differs'), (24, 'from the current energy'), (48, 'by more than its error bar'),
       (90, '<tspan class="key-ink">step down</tspan> to the next ✓ if'), (114, '<tspan class="kb">resolved</tspan>: drop &gt; error bar'),
       (138, 'or <tspan class="kb">quiet</tspan>: adds no extra noise')]
for dy, t in key:
    out.append(f'<text class="key" x="{KX}" y="{KY+dy}">{t}</text>')
out.append(f'<path d="M 830 {cy+292} V {cy+98}" stroke="{GRAY}" stroke-width="2" marker-end="url(#tip-gray)"/>')
out.append(f'<text x="815" y="{cy+195}" text-anchor="middle" class="note" transform="rotate(-90 815 {cy+195})">energy</text>')

px, py, pw, ph = D[0] + 128, D[1] + 100, 748, 180


def sl(v):
    m = abs(v)
    return math.copysign(0.8*m if m <= 1 else 0.8 + math.log10(m), v)


fmin, fmax = sl(3*min(a['x'])), sl(20)
xp = lambda r: px + (r - 0.6)/(len(a['x']) - 0.2)*pw
yp = lambda v: py + (fmax - sl(v))/(fmax - fmin)*ph
out.append(T(D[0] + 58, D[1] + 78, f"{MOL} example", "sub"))
lx = D[0] + 225
out.append(f'<circle cx="{lx+17}" cy="{D[1]+70}" r="11" fill="none" stroke="{BLUE}" stroke-width="3.5"/>')
out.append(T(lx + 42, D[1] + 78, f"STAIR: rank {rs}", "note-blue"))
out.append(f'<circle cx="{lx+249}" cy="{D[1]+70}" r="11" fill="none" stroke="{RUST}" stroke-width="3.5"/>')
out.append(T(lx + 274, D[1] + 78, f"overlap-bound cutoff: rank {rl}", "note-rust"))
out.append(f'<clipPath id="pc"><rect x="{px}" y="{py}" width="{pw}" height="{ph}"/></clipPath><g clip-path="url(#pc)">')
out.append(f'<rect x="{px}" y="{yp(1):.1f}" width="{pw}" height="{yp(-1)-yp(1):.1f}" fill="{CHEM}"/>')
for v in (-100, -1e4):
    out.append(f'<line x1="{px}" y1="{yp(v):.1f}" x2="{px+pw}" y2="{yp(v):.1f}" stroke="{GRID}" stroke-dasharray="2 5"/>')
pts = []
for r, (v, e) in enumerate(zip(a["x"], a["x_err"]), start=1):
    X, Y = xp(r), yp(v)
    pts.append(f"{X:.1f},{Y:.1f}")
    if not math.isfinite(e):
        continue
    t_, b_ = yp(v + e), yp(v - e)
    out.append(f'<path d="M {X:.1f} {t_:.1f} V {b_:.1f} M {X-5:.1f} {t_:.1f} H {X+5:.1f} M {X-5:.1f} {b_:.1f} H {X+5:.1f}" stroke="{JKD}" stroke-width="2.2" fill="none"/>')
out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{NAVY}" stroke-width="2.8" stroke-linejoin="round"/>')
for r, v in enumerate(a["x"], start=1):
    out.append(f'<circle cx="{xp(r):.1f}" cy="{yp(v):.1f}" r="5" fill="{NAVY}"/>')
out.append("</g>")
out.append(T(px + 10, yp(0) + 8, "chem. acc.", "note"))
out.append(f'<circle cx="{xp(rs):.1f}" cy="{yp(a["x"][rs-1]):.1f}" r="13" fill="none" stroke="{BLUE}" stroke-width="3.5"/>')
out.append(f'<circle cx="{xp(rl):.1f}" cy="{yp(a["x"][rl-1]):.1f}" r="13" fill="none" stroke="{RUST}" stroke-width="3.5"/>')
out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="{NAVY}" stroke-width="1.6"/>')
for v, lab in ((1, "1"), (-1, "−1"), (-100, "−10²"), (-1e4, "−10⁴")):
    out.append(f'<line x1="{px-7}" y1="{yp(v):.1f}" x2="{px}" y2="{yp(v):.1f}" stroke="{NAVY}" stroke-width="1.4"/>')
    out.append(T(px - 12, yp(v) + 8, lab, "tick", "end"))
for r in range(1, len(a['x']) + 1):
    out.append(f'<line x1="{xp(r):.1f}" y1="{py+ph}" x2="{xp(r):.1f}" y2="{py+ph+7}" stroke="{NAVY}" stroke-width="1.4"/>')
    out.append(T(xp(r), py + ph + 30, r, "tick", "middle"))
out.append(T(px + pw/2, py + ph + 63, "rank (overlap eigenvectors kept)", "axis", "middle"))
yc = py + ph/2
out.append(f'<text x="{D[0]+36}" y="{yc}" text-anchor="middle" class="axis" transform="rotate(-90 {D[0]+36} {yc})">error (chem. acc.)</text>')

ex, ey = E[0], E[1]
c1, c2 = ex + 125, ex + 382
out.append(f'<line x1="{ex+248}" y1="{ey+72}" x2="{ex+248}" y2="{ey+270}" stroke="{GRID}" stroke-width="2"/>')
out.append(T(c1, ey + 98, "STAIR", "m-blue", "middle"))
out.append(T(c2, ey + 98, "overlap-bound cutoff", "m-rust", "middle"))
out.append(T(c1, ey + 126, f"rank {rs}", "body", "middle"))
out.append(T(c2, ey + 126, f"rank {rl}", "body", "middle"))
out.append(T(ex + 22, ey + 158, "energy error", "note"))
out.append(T(c1, ey + 196, f"{1.6*a['x'][rs-1]:+.1f} mHa".replace("-", "−"), "big-blue", "middle"))
out.append(T(c2, ey + 196, f"{1.6*a['x'][rl-1]:+.0f} mHa".replace("-", "−"), "big-rust", "middle"))
out.append(T(ex + 22, ey + 228, "state fidelity", "note"))
out.append(T(c1, ey + 266, f"{100 - a['I'][rs-1]:.1f}%", "big-blue", "middle"))
out.append(T(c2, ey + 266, f"{100 - a['I'][rl-1]:.1f}%", "big-rust", "middle"))
out.append(f'<rect x="{ex+22}" y="{ey+292}" width="{E[2]-44}" height="54" rx="10" fill="{LIGHT}" stroke="{MID}" stroke-width="1.3"/>')
out.append(lines(ex + E[2]/2, ey + 314, [f"same quantum data ({MOL}, M = {NV})", "no additional measurements"], "note-strong", "middle", 25))

css = f"""
text {{ font-family: "Helvetica Neue", Arial, sans-serif; fill: {NAVY}; }}
.panel {{ fill: {WHITE}; stroke: #7f8f9b; stroke-width: 2; }}
.note-slate {{ font-size: 23px; font-weight: 500; fill: {SLATE}; }}
.mini-m {{ font-family: "Times New Roman", serif; font-weight: bold; font-size: 17px; fill: {NAVY}; }}
.key {{ font-size: 19px; fill: {GRAY}; }}
.mark-k {{ font-weight: 700; fill: {BLUE}; }}
.kb {{ font-weight: 600; fill: {BLUE}; }}
.mark-key {{ font-size: 24px; font-weight: 700; fill: {BLUE}; }}
.key-blue {{ font-weight: 600; fill: {BLUE}; }}
.key-ink {{ font-weight: 700; fill: {NAVY}; }}
.badge-xs {{ fill: {WHITE}; font-size: 17px; font-weight: 600; }}
.badge {{ fill: {WHITE}; font-size: 24px; font-weight: 600; }}
.badge-s {{ fill: {WHITE}; font-size: 21px; font-weight: 600; }}
.mini {{ fill: {WHITE}; font-size: 15px; font-weight: 600; }}
.ptitle {{ font-size: 28px; font-weight: 600; }}
.sub {{ font-size: 23px; fill: {GRAY}; }}
.eq-s {{ font-family: "Times New Roman", serif; font-size: 27px; fill: {NAVY}; }}
.fm {{ font-family: "Times New Roman", serif; font-style: italic; font-size: 27px; fill: {NAVY}; }}
.fm-s {{ font-family: "Times New Roman", serif; font-style: italic; font-size: 22px; fill: {NAVY}; }}
.tag {{ font-size: 16px; fill: {JKD}; font-weight: 600; }}
.small {{ font-size: 20px; fill: {GRAY}; }}
.small-strong {{ font-size: 20px; font-weight: 600; }}
.small-blue {{ font-size: 21px; font-weight: 500; fill: {JKD}; }}
.eq {{ font-family: "Times New Roman", serif; font-size: 33px; fill: {NAVY}; }}
.body {{ font-size: 23px; }}
.label {{ font-size: 23px; font-weight: 600; }}
.callout {{ font-size: 23px; font-weight: 600; }}
.note {{ font-size: 23px; fill: {GRAY}; }}
.note-it {{ font-size: 23px; font-style: italic; fill: {GRAY}; }}
.note-strong {{ font-size: 23px; font-weight: 600; }}
.note-blue {{ font-size: 23px; font-weight: 500; fill: {BLUE}; }}
.note-rust {{ font-size: 23px; font-weight: 500; fill: {RUST}; }}
.lead {{ font-weight: 700; fill: {NAVY}; }}
.step {{ font-size: 25px; font-weight: 600; }}
.tick {{ font-size: 23px; }}
.axis {{ font-size: 23px; }}
.mark-ok {{ font-size: 29px; font-weight: 700; fill: {BLUE}; }}
.mark-gray {{ font-size: 29px; font-weight: 700; fill: {MID}; }}
.mark-no {{ font-size: 29px; font-weight: 700; fill: {RUST}; }}
.riser-blue {{ font-size: 23px; font-weight: 600; fill: {BLUE}; }}
.riser-rust {{ font-size: 23px; font-weight: 600; fill: {RUST}; }}
.stop {{ font-size: 25px; font-weight: 700; }}
.m-blue {{ font-size: 28px; font-weight: 600; fill: {BLUE}; }}
.m-rust {{ font-size: 23px; font-weight: 600; fill: {RUST}; }}
.big-blue {{ font-size: 38px; font-weight: 600; fill: {BLUE}; }}
.big-rust {{ font-size: 38px; font-weight: 600; fill: {RUST}; }}
"""
tips = "".join(f'<marker id="tip-{nm}" markerUnits="userSpaceOnUse" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="12" markerHeight="12" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>'
               for nm, c in (("gray", GRAY), ("blue", BLUE), ("rust", RUST), ("navy", NAVY)))
svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<defs><style><![CDATA[{css}]]></style>{tips}</defs><rect width="{W}" height="{H}" fill="{WHITE}"/>'
       + "".join(out) + "</svg>\n")
FIGURES.mkdir(parents=True, exist_ok=True)
OUT.write_text(svg)
(FIGURES / "fig1_overview2026.html").write_text(
    f'<!doctype html><html><head><meta charset="utf-8"><style>@page {{ size: {W}px {H}px; margin: 0; }}'
    f'html,body {{ margin:0; padding:0; width:{W}px; height:{H}px; overflow:hidden; }} img {{ display:block; width:{W}px; height:{H}px; }}</style></head>'
    f'<body><img src="fig1_overview2026.svg"></body></html>')
