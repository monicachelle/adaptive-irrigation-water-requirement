"""Shared Plotting Utilities and Publication-Grade Styling Module.

Provides standard formatting, styling, and figure-splitting utilities across all
signal processing, machine learning, and explainability visualizations.

Key Standards:
- Maximum 2 subplots per figure, vertically arranged.
- High-resolution export (600 DPI).
- IEEE-style clean white backgrounds with subtle gridlines.
- Consistent bold typography for titles, axis labels, tick marks, and legends.
"""

import io
from pathlib import Path
import shutil
import time
from typing import List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Standard Font Size & Formatting Specifications
# ---------------------------------------------------------------------------
FONT_FAMILY = "Times New Roman"
MAIN_TITLE_SIZE = 14
SUBPLOT_TITLE_SIZE = 12
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 10
LEGEND_FONT_SIZE = 9.5
SUBPLOT_LABEL_SIZE = 12
DPI_EXPORT = 600           # High resolution 600 DPI


def setup_publication_theme() -> None:
    """Configure Matplotlib globally for clean, publication-grade aesthetics."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "figure.edgecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#1e293b",
        "axes.linewidth": 1.0,
        "axes.titlesize": SUBPLOT_TITLE_SIZE,
        "axes.titleweight": "bold",
        "axes.labelsize": AXIS_LABEL_SIZE,
        "axes.labelweight": "bold",
        "axes.labelcolor": "#0f172a",
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "xtick.color": "#0f172a",
        "ytick.color": "#0f172a",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.45,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#94a3b8",
        "font.family": FONT_FAMILY,
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.dpi": DPI_EXPORT,
        "savefig.bbox": "tight"
    })


def format_axis(
    ax: plt.Axes,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    show_grid: bool = True,
    grid_linestyle: str = "-",
    grid_alpha: float = 0.45
) -> None:
    """Apply strict bold typography and clean borders to a single matplotlib axis."""
    if title:
        ax.set_title(title, fontsize=SUBPLOT_TITLE_SIZE, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=6)

    # Force tick labels to be bold and legible
    for label in ax.get_xticklabels():
        label.set_fontsize(TICK_LABEL_SIZE)
        label.set_fontweight("bold")
    for label in ax.get_yticklabels():
        label.set_fontsize(TICK_LABEL_SIZE)
        label.set_fontweight("bold")

    # Spines styling
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#1e293b")

    if show_grid:
        ax.grid(True, linestyle=grid_linestyle, linewidth=0.6, alpha=grid_alpha, color="#cbd5e1")


def add_subplot_label(
    ax: plt.Axes,
    label: str,
    x: float = 0.988,
    y: float = 0.94,
    fontsize: int = SUBPLOT_LABEL_SIZE,
    zorder: int = 3
) -> None:
    """Place a bold subplot identifier such as (a) or (b) inside the axes."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=fontsize,
        fontweight="bold",
        color="#0f172a",
        zorder=zorder
    )


def format_legend(ax: plt.Axes, loc: str = "upper right", ncol: int = 1) -> None:
    """Format the axis legend with bold text, white background, and clean outline."""
    legend = ax.legend(loc=loc, ncol=ncol, frameon=True, facecolor="white", edgecolor="#94a3b8")
    if legend:
        legend.get_frame().set_linewidth(0.8)
        legend.get_frame().set_alpha(0.95)
        for text in legend.get_texts():
            text.set_fontsize(LEGEND_FONT_SIZE)
            text.set_fontweight("bold")


def create_two_panel_figure(
    figsize: Tuple[float, float] = (14.0, 7.2),
    sharex: bool = False,
    gridspec_kw: Optional[dict] = None
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Create a standardized two-subplot vertical figure (one graph above the other)."""
    setup_publication_theme()
    fig, axes = plt.subplots(
        2, 1,
        figsize=figsize,
        sharex=sharex,
        gridspec_kw=gridspec_kw or {"height_ratios": [1, 1], "hspace": 0.35}
    )
    fig.patch.set_facecolor("white")
    return fig, axes


def create_single_panel_figure(
    figsize: Tuple[float, float] = (14.0, 4.5)
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a standardized single-subplot figure for odd-remainder graphs."""
    setup_publication_theme()
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")
    return fig, ax


def save_publication_figure(
    fig: plt.Figure,
    save_paths: Union[Path, List[Path]],
    dpi: int = DPI_EXPORT
) -> None:
    """Save figure with high-resolution 600 DPI export to one or more file paths.
    
    Renders cleanly into an in-memory byte buffer first to avoid filesystem/antivirus
    handle locks on Windows, then writes to all target paths.
    """
    if isinstance(save_paths, (str, Path)):
        save_paths = [Path(save_paths)]

    fig.tight_layout()
    
    # Render into in-memory buffer to guarantee clean single-pass encoding
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
    buf.seek(0)
    image_bytes = buf.getvalue()
    buf.close()
    plt.close(fig)

    # Write image bytes to all specified destinations
    for target_path in save_paths:
        p = Path(target_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                with open(p, "wb") as f:
                    f.write(image_bytes)
                print(f"  [+] Saved High-Res Figure (600 DPI) to: {p.name}")
                break
            except Exception as e:
                if attempt == 4:
                    print(f"  [!] Note saving figure to {p.name}: {e}")
                else:
                    time.sleep(0.3)
