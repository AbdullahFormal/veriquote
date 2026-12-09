"""Shared figure style for the IEEE Access version of the paper.

IEEE Access asks for figure text of about 8 to 10 pt in Times New Roman,
Helvetica, Arial, Cambria, or Symbol, and for subfigure labels (a), (b), ...
centered below each panel in 8 pt Times New Roman. Figures are drawn at the
width they are printed at, so these sizes hold on the page.
"""
import matplotlib.pyplot as plt

COL_W = 3.36   # IEEE Access column width, inches (85.3 mm)
TEXT_W = 6.99  # IEEE Access text width, inches (177.5 mm)

STYLE = {"font.size": 8.5, "font.family": "serif",
         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
         "mathtext.fontset": "stix", "axes.linewidth": 0.6,
         "axes.labelsize": 8.5, "axes.titlesize": 9, "legend.fontsize": 8,
         "legend.title_fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}


def apply():
    plt.rcParams.update(STYLE)


def sublabels(fig, axes, labels, gap_pt=3.0):
    """Write '(a) ...' centered below each panel, all on one line under the
    lowest tick label or axis label. Call after tight_layout."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bottom = min(inv.transform((0, ax.get_tightbbox(r).y0))[1] for ax in axes)
    dy = gap_pt / 72 / fig.get_figheight()
    for ax, lab in zip(axes, labels):
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, bottom - dy, lab, ha="center", va="top",
                 fontsize=8, family="serif")
