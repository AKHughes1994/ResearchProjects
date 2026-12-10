#!/usr/bin/env python3
"""
The target's snapshot (within-observation) light curves of epochs A, B and C, as in the paper, from
../observations/snapshots/ and ../observations/spectra/. One column per epoch:

    - top: Stokes I above V/I (%) of every snapshot as measured (V/I wherever Stokes I is positive, both errors
      propagated), against minutes since the first snapshot, joined by a dashed line; the full-observation value as
      a blue dashed line across the observation. The epoch letter (red) and start time label each column.
    - INSET_EPOCHS: an inset of the field (check) source's Stokes I on the same y range: the flux scale is stable.
    - bottom: the full-observation spectrum, Stokes I (log) above V/I per channel. If fit_spectra.py has been run, its
      preferred fit (median and 16-84%, blue) and the channel-weighted mean V/I (blue band) are drawn, and the
      example snapshots of HIGHLIGHT_EPOCH are marked I-III in time order (brightest, most significant floor,
      highest break frequency).

Usage (from this directory):  python3 plot_snapshots.py      -> ../plots/snapshot_light_curves.{pdf,png}
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects

from style import (ERROR_COLOUR, ERRORBAR_WIDTH, FIG_WIDTH_WIDE_IN, setup_style, style_axis, save_figure,
                   frequency_range, format_frequency_axis)
from spectral_model import FIT_DIR, RESULTS_TABLE, model_flux

# =================================================================
# SETTINGS
# =================================================================

SNAPSHOT_DIR = '../observations/snapshots'
SPECTRA_DIR = '../observations/spectra'
OUTPUT_STEM = '../plots/snapshot_light_curves'
EPOCHS = ('A', 'B', 'C')
INSET_EPOCHS = ('A',)         # Stokes I panels with the field-source inset
HIGHLIGHT_EPOCH = 'A'         # Epoch whose example snapshots are marked I-III (needs fit_spectra.py's results)
V_FRAC_RANGES = {'A': (-20.0, 120.0), 'B': (-20.0, 120.0), 'C': (-120.0, 20.0)}   # V/I axis per epoch (%)

MARKER_SIZE = 3.0
SPECTRUM_MARKER_SIZE = 2.5
LINEWIDTH = 0.8
MFS_COLOUR = 'C0'             # Full-observation value and spectral fits
FIT_ALPHA = 0.3
LETTER_COLOUR = 'red'
HIGHLIGHT_COLOUR = 'C0'       # Example snapshots: aura and numeral
HIGHLIGHT_RIGHT = ('II', 'III')   # Numerals placed right of their point (the others above)
INSET_BOUNDS = (0.58, 0.68, 0.35, 0.28)   # Inset in its panel: left, bottom, width, height (axes fraction)
YLIM_PAD, YLIM_TOP_PAD = 0.05, 0.25       # Stokes I range: padding below and above (room for the inset)
HEIGHT_RATIOS = (2.0, 1.0)    # Stokes I : V/I


# =================================================================
# DATA
# =================================================================

def read(path):
    return pd.read_csv(path, comment='#')


def circular_fraction(d):
    """V/I (%) and its error wherever Stokes I is positive, both errors propagated."""
    i, ie, v, ve = (d[c].to_numpy() for c in ('I_mJy', 'I_err_mJy', 'V_mJy', 'V_err_mJy'))
    i = np.where(i > 0, i, np.nan)   # Undefined where Stokes I is not positive
    return 100 * v / i, 100 * np.sqrt((ve / i) ** 2 + (v * ie / i ** 2) ** 2)


def read_fits():
    """fit_spectra.py's results table (preferred fits), or None if it has not been run."""
    return read(RESULTS_TABLE) if os.path.exists(RESULTS_TABLE) else None


def example_snapshots(fits, snaps):
    """[(numeral, row in snaps)] of HIGHLIGHT_EPOCH: brightest, most significant floor, highest break, in time order."""
    rows = fits[(fits['epoch'] == HIGHLIGHT_EPOCH) & (fits['snapshot'] >= 0)]
    if rows.empty:
        return []
    floors = rows[rows['floor_fitted'] == 1]
    picks = {int(rows.loc[rows['mfs_I_mJy'].idxmax(), 'snapshot']),
             int(rows.loc[rows['nu_br'].idxmax(), 'snapshot'])}
    if not floors.empty:
        picks.add(int(floors.loc[floors['floor_dchi2'].idxmax(), 'snapshot']))
    index = [int(np.flatnonzero(snaps['snapshot'].to_numpy() == k)[0]) for k in picks]
    return list(zip(('I', 'II', 'III'), sorted(index)))


# =================================================================
# PLOTTING
# =================================================================

def plot_series(ax, t, y, err, field=False):
    """Snapshots as measured: black error bars; the target as black circles joined by a dashed line, the field as dots."""
    if not field:
        ax.plot(t, y, color='black', ls='--', lw=LINEWIDTH, zorder=1)
    ax.errorbar(t, y, yerr=err, fmt='none', ecolor=ERROR_COLOUR, elinewidth=ERRORBAR_WIDTH, capsize=0, zorder=2)
    ax.plot(t, y, marker='.' if field else 'o', ls='', ms=None if field else MARKER_SIZE, color='black', zorder=3)


def plot_full(ax, full, value, t0):
    """The full-observation value as a line across the observation (centre +/- duration / 2)."""
    centre, half = (full['mjd_mid'] - t0) * 1440, full['duration_s'] / 120
    ax.plot([centre - half, centre + half], [value] * 2, color=MFS_COLOUR, ls='--', lw=LINEWIDTH, zorder=60)


def data_ylim(tables):
    """Stokes I range of every point with its error: pinned at zero if all positive, padded."""
    lo = min(np.nanmin(d['I_mJy'] - d['I_err_mJy']) for d in tables)
    hi = max(np.nanmax(d['I_mJy'] + d['I_err_mJy']) for d in tables)
    lo = 0.0 if lo >= 0 else lo - YLIM_PAD * (hi - lo)
    return lo, hi + YLIM_TOP_PAD * (hi - lo)


def add_inset(ax, field, field_full, t0):
    """The field source's Stokes I, inset in the upper right of the panel, on the panel's y range."""
    inset = ax.inset_axes(INSET_BOUNDS)
    plot_series(inset, (field['mjd_mid'] - t0) * 1440, field['I_mJy'], field['I_err_mJy'], field=True)
    plot_full(inset, field_full, field_full['I_mJy'], t0)
    inset.axhline(0.0, color='black', lw=0.6, zorder=0)
    inset.set_ylim(ax.get_ylim())
    style_axis(inset)
    inset.tick_params(which='major', length=3, width=0.8)
    inset.tick_params(which='minor', length=1.5, width=0.6)
    inset.tick_params(which='both', labelbottom=False, labelleft=False)   # Ticks only: the range is the panel's
    for spine in inset.spines.values():
        spine.set_linewidth(0.8)
    inset.set_zorder(40)


def highlight(ax, x, y, numeral, label=True):
    """A blue aura behind the point and (label) its numeral."""
    ax.plot(x, y, marker='o', ls='none', ms=9, color=HIGHLIGHT_COLOUR, alpha=0.35, mec='none', zorder=0.5)
    if label:
        right = numeral in HIGHLIGHT_RIGHT
        ax.annotate(numeral, xy=(x, y), xytext=(5, 0) if right else (0, 5), textcoords='offset points',
                    ha='left' if right else 'center', va='center' if right else 'bottom', color=HIGHLIGHT_COLOUR,
                    fontweight='bold', fontsize=8, zorder=100,
                    path_effects=[patheffects.withStroke(linewidth=3.0, foreground='white')])


def draw_spectrum(ax_i, ax_v, spec, letter, fits, xlim):
    """The full-observation spectrum: Stokes I (log) with the preferred fit, above V/I with its channel mean."""
    f = spec['freq_GHz'].to_numpy()
    pos = spec['I_mJy'] > 0
    style = {'fmt': 'o', 'ms': SPECTRUM_MARKER_SIZE, 'color': 'black', 'ecolor': ERROR_COLOUR,
             'elinewidth': ERRORBAR_WIDTH, 'capsize': 0, 'zorder': 3}
    ax_i.errorbar(f[pos], spec['I_mJy'][pos], spec['I_err_mJy'][pos], **style)
    row = None if fits is None else fits[(fits['epoch'] == letter) & (fits['snapshot'] < 0)]
    if row is not None and not row.empty and os.path.exists(f"{FIT_DIR}/{row.iloc[0]['draws']}"):
        row = row.iloc[0]
        with np.load(f"{FIT_DIR}/{row['draws']}") as d:
            draws = {k: d[k][:, None] for k in ('S', 'nu_br', 'alpha1', 'alpha2', 'alpha', 'floor') if k in d.files}
        grid = np.linspace(f.min(), f.max(), 300)
        lo, med, hi = np.percentile(model_flux(row['model'], grid[None, :], draws), (16, 50, 84), axis=0)
        ax_i.fill_between(grid, lo, hi, color=MFS_COLOUR, alpha=FIT_ALPHA, lw=0, zorder=1)
        ax_i.plot(grid, med, color=MFS_COLOUR, lw=1.2, zorder=4)
        ax_v.axhspan(row['cp_wavg'] - row['cp_werr'], row['cp_wavg'] + row['cp_werr'], color=MFS_COLOUR,
                     alpha=FIT_ALPHA, lw=0, zorder=0.8)
        ax_v.axhline(row['cp_wavg'], color=MFS_COLOUR, lw=1.0, zorder=4)
    ax_i.set_yscale('log')
    style_axis(ax_i, log_y=True)
    ax_i.tick_params(labelbottom=False)

    frac, err = circular_fraction(spec)
    ax_v.axhline(0.0, color='black', lw=0.8, zorder=0)
    ax_v.errorbar(f, frac, err, **style)
    ax_v.set_ylim(*V_FRAC_RANGES[letter])
    style_axis(ax_v)
    for ax in (ax_i, ax_v):   # After style_axis: fixed ticks, minor ticks, the common range
        format_frequency_axis(ax, xlim)


def make_figure():
    setup_style()
    fits = read_fits()
    n = len(EPOCHS)
    fig = plt.figure(figsize=(FIG_WIDTH_WIDE_IN, 5.4))
    outer = fig.add_gridspec(2, 1, height_ratios=(3, 3), hspace=0.32)
    top, bottom = (outer[k].subgridspec(2, n, height_ratios=HEIGHT_RATIOS, hspace=0.05, wspace=0.22) for k in (0, 1))
    axes = np.array([[fig.add_subplot(top[r, c]) for c in range(n)] for r in range(2)])
    spec_axes = np.array([[fig.add_subplot(bottom[r, c]) for c in range(n)] for r in range(2)])
    full = read(f'{SNAPSHOT_DIR}/full_observations.csv').set_index('epoch')
    field_full = read(f'{SNAPSHOT_DIR}/field_full_observations.csv').set_index('epoch')
    spectra = {letter: read(f'{SPECTRA_DIR}/spectrum_{letter}_full.csv') for letter in EPOCHS}
    xlim = frequency_range(np.concatenate([s['freq_GHz'] for s in spectra.values()]))   # Common to the epochs

    for col, letter in enumerate(EPOCHS):
        ax_i, ax_v = axes[:, col]
        ax_i.sharex(ax_v)
        spec_axes[0, col].sharex(spec_axes[1, col])
        snaps = read(f'{SNAPSHOT_DIR}/snapshots_{letter}.csv')
        field = read(f'{SNAPSHOT_DIR}/field_snapshots_{letter}.csv')
        t0 = snaps['mjd_mid'].iloc[0]
        t = (snaps['mjd_mid'] - t0).to_numpy() * 1440

        plot_series(ax_i, t, snaps['I_mJy'], snaps['I_err_mJy'])
        plot_full(ax_i, full.loc[letter], full.loc[letter, 'I_mJy'], t0)
        frac, err = circular_fraction(snaps)
        plot_series(ax_v, t, frac, err)
        plot_full(ax_v, full.loc[letter], 100 * full.loc[letter, 'V_mJy'] / full.loc[letter, 'I_mJy'], t0)
        for ax in (ax_i, ax_v):
            ax.axhline(0.0, color='black', lw=0.8, zorder=0)
            style_axis(ax)
        ax_i.tick_params(labelbottom=False)
        ax_v.set_ylim(*V_FRAC_RANGES[letter])

        inset = letter in INSET_EPOCHS
        ax_i.set_ylim(*data_ylim([snaps, field] if inset else [snaps]))
        if inset:
            add_inset(ax_i, field, field_full.loc[letter], t0)
        if letter == HIGHLIGHT_EPOCH and fits is not None:
            for numeral, k in example_snapshots(fits, snaps):
                highlight(ax_i, t[k], snaps['I_mJy'].iloc[k], numeral)
                highlight(ax_v, t[k], frac[k], numeral, label=False)

        # Epoch letter (red, top left) and start time above the panel
        ax_i.text(0.03, 0.96, letter, transform=ax_i.transAxes, ha='left', va='top', fontsize=10, fontweight='bold',
                  color=LETTER_COLOUR, zorder=100, path_effects=[patheffects.withStroke(linewidth=3.0, foreground='white')])
        start = datetime.strptime(snaps['t_mid_utc'].iloc[0][:16], '%Y-%m-%dT%H:%M')
        ax_i.set_title(start.strftime('%Y %b %d %H:%M'), fontsize=9, pad=3)

        draw_spectrum(*spec_axes[:, col], spectra[letter], letter, fits, xlim)

    axes[0, 0].set_ylabel(r'Stokes $I$ (mJy)')
    axes[1, 0].set_ylabel(r'$V/I$ (%)')
    spec_axes[0, 0].set_ylabel(r'Stokes $I$ (mJy)')
    spec_axes[1, 0].set_ylabel(r'$V/I$ (%)')
    axes[1, n // 2].set_xlabel('Time since observation start (min)')
    spec_axes[1, n // 2].set_xlabel('Frequency (GHz)')
    fig.align_ylabels(list(axes[:, 0]) + list(spec_axes[:, 0]))
    return fig


def main():
    os.makedirs(os.path.dirname(OUTPUT_STEM), exist_ok=True)
    save_figure(make_figure(), OUTPUT_STEM)


if __name__ == '__main__':
    main()
