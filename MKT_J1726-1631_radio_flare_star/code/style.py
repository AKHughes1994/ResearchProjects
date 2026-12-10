"""
The paper's plotting style, shared by the scripts here: serif STIX text and maths, inward ticks on every side with
minor ticks, black-edged markers with black error bars, and every figure saved as .pdf and .png.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (AutoMinorLocator, FixedLocator, FormatStrFormatter, LogLocator, MultipleLocator,
                               NullFormatter)

FIG_WIDTH_IN = 3.6            # One journal column
FIG_WIDTH_WIDE_IN = 7.2       # Two columns
FONT_SIZE = 9
MARKER_SIZE = 4.0
MARKER_EDGE_COLOUR = 'black'
MARKER_EDGE_WIDTH = 0.6
ERROR_COLOUR = 'black'
ERRORBAR_WIDTH = 0.8
AXIS_LINEWIDTH = 1.0
TICK_MAJOR = {'length': 6, 'width': 1.0}
TICK_MINOR = {'length': 3, 'width': 0.7}
FREQ_TICKS_GHZ = (0.9, 1.0, 1.2, 1.4, 1.6)   # Frequency axes: labelled ticks ...
FREQ_MINOR_STEP_GHZ = 0.05    # ... and minor ticks every this
FREQ_PAD_FRACTION = 0.03      # Frequency range: the channels' span (log), padded by this fraction each side


def setup_style():
    """Fonts, ticks and marker defaults; call once before making a figure."""
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': FONT_SIZE, 'axes.labelsize': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE - 1, 'ytick.labelsize': FONT_SIZE - 1, 'legend.fontsize': FONT_SIZE - 1,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'lines.markersize': MARKER_SIZE, 'lines.markeredgewidth': MARKER_EDGE_WIDTH, 'errorbar.capsize': 0,
        'legend.frameon': False, 'axes.linewidth': AXIS_LINEWIDTH,
        'xtick.major.width': TICK_MAJOR['width'], 'ytick.major.width': TICK_MAJOR['width'],
        'xtick.minor.width': TICK_MINOR['width'], 'ytick.minor.width': TICK_MINOR['width'],
        'xtick.major.size': TICK_MAJOR['length'], 'ytick.major.size': TICK_MAJOR['length'],
        'xtick.minor.size': TICK_MINOR['length'], 'ytick.minor.size': TICK_MINOR['length'],
    })


def style_axis(ax, log_x=False, log_y=False):
    """Inward ticks on all sides with minor ticks (log minor ticks on log axes)."""
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.tick_params(which='major', **TICK_MAJOR)
    ax.tick_params(which='minor', **TICK_MINOR)
    ax.xaxis.set_minor_locator(LogLocator(subs='auto') if log_x else AutoMinorLocator())
    ax.yaxis.set_minor_locator(LogLocator(subs='auto') if log_y else AutoMinorLocator())
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)


def frequency_range(freqs):
    """Common frequency axis range (GHz) of all the given channel frequencies, padded by FREQ_PAD_FRACTION in log."""
    lo, hi = np.log10(np.nanmin(freqs)), np.log10(np.nanmax(freqs))
    pad = FREQ_PAD_FRACTION * (hi - lo)
    return 10 ** (lo - pad), 10 ** (hi + pad)


def format_frequency_axis(ax, xlim):
    """Frequency axis: plain-number ticks at FREQ_TICKS_GHZ, minor ticks every FREQ_MINOR_STEP_GHZ, range xlim (call
    after style_axis, which would replace the minor ticks)."""
    ax.xaxis.set_major_locator(FixedLocator(FREQ_TICKS_GHZ))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_locator(MultipleLocator(FREQ_MINOR_STEP_GHZ))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*xlim)


def save_figure(fig, stem):
    """Write <stem>.pdf and <stem>.png, tightly cropped."""
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f'Saved {stem}.{ext}')
    plt.close(fig)
