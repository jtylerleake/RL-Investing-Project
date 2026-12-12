"""Shared style for every report figure.

Figures are drawn at their final display size (a 9 x ~5.2 in content
area), so font sizes are real point sizes: nothing below 10 pt. Muted navy /
red family, gray spines, no figure titles (captions carry them), Title Case
panel titles, legends centered beneath the plot, 300 dpi PNG.
"""

import glob
import os
import sys
from typing import List, Optional, Sequence

import matplotlib

# figure content area, inches
FULL_WIDTH = 9.0
HALF_WIDTH = 4.3
FULL_HEIGHT = 5.2
DPI = 300

NAVY = '#1E5288'
RED = '#9E0000'
GRAY = '#595959'
LIGHT_GRAY = '#BFBFBF'
GRID = '#E6E6E6'
# categorical series: navy, red, then muted complements
SERIES = [NAVY, RED, '#4E8A5B', '#C08A1E', '#6C5B9A', '#3F9AAE', GRAY]

_FONT_FAMILY: Optional[str] = None


def pyplot():
    """pyplot on a non-interactive backend (unless one was already chosen)."""
    if 'matplotlib.pyplot' not in sys.modules:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _register_font() -> str:
    """Aptos when Office's font cache has it, else Calibri,
    else matplotlib's default."""
    global _FONT_FAMILY
    if _FONT_FAMILY is not None:
        return _FONT_FAMILY
    from matplotlib import font_manager
    cache = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'FontCache', '4',
                         'CloudFonts', 'Aptos', '*.ttf')
    for path in glob.glob(cache):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:  # an unreadable cache file: skip it
            continue
    names = {f.name for f in font_manager.fontManager.ttflist}
    _FONT_FAMILY = next((n for n in ('Aptos', 'Calibri') if n in names), 'DejaVu Sans')
    return _FONT_FAMILY


def apply() -> None:
    """Set matplotlib's defaults to the report style."""
    family = _register_font()
    matplotlib.rcParams.update({
        'font.family': family,
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.titlecolor': '#000000',
        'axes.labelsize': 11,
        'axes.labelcolor': '#000000',
        'axes.edgecolor': '#7F7F7F',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'xtick.color': GRAY,
        'ytick.color': GRAY,
        'xtick.labelcolor': '#000000',
        'ytick.labelcolor': '#000000',
        'legend.fontsize': 11,
        'legend.frameon': False,
        'lines.linewidth': 1.6,
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': f'{family}:italic',
        'mathtext.bf': f'{family}:bold',
        'savefig.dpi': DPI,
        'figure.dpi': 100,
    })


def centered_legend(fig, handles: Sequence, labels: Sequence[str], title: Optional[str] = None,
                    ncol: Optional[int] = None) -> None:
    """One legend row centered beneath the plot area (call after layout)."""
    if not handles:
        return
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=ncol or len(handles), title=title, title_fontsize=11,
               handlelength=1.8, columnspacing=1.6, borderaxespad=0.2)


def save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor='white')
    pyplot().close(fig)
    return path


def title_case(text: str) -> str:
    """Capitalize each word's first letter, leaving the rest (symbols, units,
    acronyms) alone."""
    return ' '.join(w[:1].upper() + w[1:] if w[:1].isalpha() else w for w in text.split(' '))


def series_colors(n: int) -> List[str]:
    return [SERIES[i % len(SERIES)] for i in range(n)]
