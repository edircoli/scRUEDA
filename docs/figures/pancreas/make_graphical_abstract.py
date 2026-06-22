"""Conceptual graphical abstract for scRUEDA. Run with any env that has matplotlib.
   Output: graphical_abstract.png (same directory)."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, PathPatch
from matplotlib.path import Path
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

rng = np.random.default_rng(3)
plt.rcParams.update({"font.family": "DejaVu Sans"})

INK   = "#243B53"
MOUSE = "#3B6FB6"
HUMAN = "#D2691E"
HEAL  = "#2F9E44"
T2D   = "#C92A4A"
TEAL  = "#0E7C86"
SOFT  = "#52606D"
flow_cmap = LinearSegmentedColormap.from_list("flow", [MOUSE, "#7C5BC2", HUMAN])

fig = plt.figure(figsize=(16.5, 9.2), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16.5); ax.set_ylim(0, 9.2); ax.axis("off")
ax.set_aspect("equal")

def cloud(cx, cy, n, color, marker="o", s=42, spread=0.42, alpha=0.9, hollow=False, ec=None):
    p = rng.normal([cx, cy], spread, size=(n, 2))
    ax.scatter(p[:,0], p[:,1], s=s, marker=marker,
               c="none" if hollow else color,
               edgecolors=(ec or color) if hollow else "white",
               linewidths=1.0 if hollow else 0.5, alpha=alpha, zorder=6)
    return p

def draw_mouse(cx, cy, sc=1.0, color="#8C9BAB"):
    ax.add_patch(Ellipse((cx, cy), 2.5*sc, 1.7*sc, fc=color, ec="white", lw=2, zorder=5))
    hx = cx + 1.25*sc
    ax.add_patch(Circle((hx, cy), 0.78*sc, fc=color, ec="white", lw=2, zorder=6))
    ax.add_patch(Circle((cx+0.9*sc, cy+0.85*sc), 0.42*sc, fc=color, ec="white", lw=2, zorder=5))
    ax.add_patch(Circle((hx+0.55*sc, cy+0.35*sc), 0.10*sc, fc=INK, zorder=7))
    ax.add_patch(Circle((hx+0.78*sc, cy-0.05*sc), 0.09*sc, fc="#E8A0A0", zorder=7))
    tail = Path([(cx-1.2*sc, cy), (cx-2.4*sc, cy+0.5*sc), (cx-2.4*sc, cy-0.7*sc), (cx-3.1*sc, cy-0.2*sc)],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(PathPatch(tail, fc="none", ec=color, lw=3, zorder=4))

def draw_human(cx, cy, sc=1.0, color="#E8B48C"):
    ax.add_patch(Circle((cx, cy+0.95*sc), 0.72*sc, fc=color, ec="white", lw=2, zorder=6))
    sh = Path([(cx-1.5*sc, cy-1.4*sc), (cx-1.35*sc, cy+0.3*sc), (cx, cy+0.55*sc),
               (cx+1.35*sc, cy+0.3*sc), (cx+1.5*sc, cy-1.4*sc)],
              [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO])
    ax.add_patch(PathPatch(sh, fc=color, ec="white", lw=2, zorder=5))

# title
ax.text(8.25, 8.72, "Teaching mouse data to speak human",
        ha="center", fontsize=25, fontweight="bold", color=INK)
ax.text(8.25, 8.18, "$in\\ silico$ humanization of single-cell transcriptomes with cross-species flow matching",
        ha="center", fontsize=14, color=SOFT, style="italic")

# left - mouse
draw_mouse(2.0, 6.45, sc=1.05)
ax.text(2.0, 7.7, "MOUSE", ha="center", fontsize=15, fontweight="bold", color=MOUSE)
cloud(1.35, 4.65, 26, HEAL, spread=0.40)
cloud(2.75, 4.5, 26, T2D, spread=0.40)
ax.text(2.0, 3.2, "abundant data\nhealthy $+$ diabetic", ha="center", fontsize=12, color=INK, linespacing=1.3)
ax.text(2.0, 2.4, "(disease easy to study)", ha="center", fontsize=10, color=SOFT, style="italic")

# right - human
draw_human(14.5, 6.95, sc=1.05)
ax.text(14.5, 8.05, "HUMAN", ha="center", fontsize=15, fontweight="bold", color=HUMAN)
cloud(13.6, 4.55, 24, HEAL, spread=0.40)
ax.add_patch(Circle((15.2, 3.95), 0.92, fc="none", ec=T2D, lw=2.2, ls=(0,(4,3)), zorder=5))
ax.text(15.2, 3.9, "?", ha="center", va="center", fontsize=40, fontweight="bold",
        color=T2D, alpha=0.18, zorder=4)
ax.text(14.5, 2.65, "diabetic cells\nscarce / unmeasured", ha="center", fontsize=12, color=INK, linespacing=1.3)

# center - shared latent space lens
ax.add_patch(Ellipse((8.25, 5.2), 4.6, 3.0, fc="#EEF4F6", ec=TEAL, lw=2.2, alpha=0.95, zorder=2))
ctc = ["#4E79A7","#F28E2B","#59A14F","#E15759","#B07AA1"]
for k in range(5):
    c = np.array([8.25, 5.2]) + rng.normal(0, [1.4, 0.85])
    for mk in ["o","^"]:
        p = c + rng.normal(0, 0.30, size=(10,2))
        ax.scatter(p[:,0], p[:,1], s=24, marker=mk, c=ctc[k], alpha=0.85,
                   edgecolors="white", linewidths=0.3, zorder=3)
ax.text(8.25, 6.95, "shared latent space", ha="center", fontsize=13, fontweight="bold", color=TEAL, zorder=4)
ax.text(8.25, 3.55, "ESM-2 macrogenes · no 1:1 orthologs", ha="center", fontsize=10.5, color=SOFT, zorder=4)

# flow ribbon
def gradient_curve(p0, p1, lift, lw=3.0, n=120, zorder=4, alpha=0.95):
    t = np.linspace(0, 1, n)
    ctrl = [(p0[0]+p1[0])/2, max(p0[1], p1[1])+lift]
    bx = (1-t)**2*p0[0] + 2*(1-t)*t*ctrl[0] + t**2*p1[0]
    by = (1-t)**2*p0[1] + 2*(1-t)*t*ctrl[1] + t**2*p1[1]
    pts = np.column_stack([bx, by]).reshape(-1,1,2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=flow_cmap, lw=lw, alpha=alpha, zorder=zorder, capstyle="round")
    lc.set_array(t); ax.add_collection(lc)

for i in range(5):
    gradient_curve((3.3, 4.65+(i-2)*0.32), (13.0, 4.1+(i-2)*0.20), lift=1.0+0.25*i, lw=3.4, alpha=0.9)
ax.add_patch(FancyArrowPatch((13.0, 4.1), (14.2, 3.98), arrowstyle="-|>",
             mutation_scale=30, lw=0, color=HUMAN, zorder=7))

# generated cells filling the gap
cloud(15.2, 3.95, 18, T2D, marker="^", s=46, spread=0.45, alpha=0.95)
ax.text(15.2, 5.15, "generated", ha="center", fontsize=11, color=T2D, fontweight="bold",
        style="italic", zorder=8)

# conditioning pills
for lab, xx in [("cell type", 6.5), ("disease state", 9.9)]:
    ax.add_patch(FancyBboxPatch((xx-0.95, 7.35), 1.9, 0.5,
                 boxstyle="round,pad=0.02,rounding_size=0.25", fc="white", ec=TEAL, lw=1.4, zorder=8))
    ax.text(xx, 7.6, lab, ha="center", va="center", fontsize=10, color=TEAL, fontweight="bold", zorder=9)
ax.text(8.25, 7.95, "conditional flow matching", ha="center", fontsize=11, color=INK, fontweight="bold", zorder=8)

# bottom banner
ax.add_patch(FancyBboxPatch((0.6, 0.55), 15.3, 1.45,
             boxstyle="round,pad=0.02,rounding_size=0.18", fc="#FFF4EC", ec=HUMAN, lw=2.0, zorder=2))
ax.text(8.25, 1.52, "Reconstruct the human disease state that was never measured",
        ha="center", fontsize=15.5, fontweight="bold", color=INK, zorder=3)
ax.text(8.25, 0.92,
        "Learn one space where mouse and human cells meet, then flow across it — recovering human diabetic cells from mouse, "
        "with their markers, disease programs and gene modules intact.",
        ha="center", fontsize=11.3, color=SOFT, zorder=3)

fig.savefig("graphical_abstract.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved graphical_abstract.png")
