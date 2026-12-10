#!/usr/bin/env python3
"""
The target's long-term MeerKAT light curve from ../observations/mfs_epochs.csv, as in the paper: Stokes I (log) above
the circular polarisation fraction V/I (%), against MJD, with calendar dates along the top.

    - L-band circles (blue), S-band squares (green); each band's points joined in time order (L dashed, S solid).
    - Detections (|flux| / err >= DETECT_SIGMA): filled markers with black error bars. Stokes I non-detections:
      translucent hatched markers with a downward arrow at the limit max(I + DETECT_SIGMA err, DETECT_SIGMA err).
    - V/I where Stokes I is detected. Where Stokes V is not detected, a shaded region in the band colour spans the
      measured V/I +/- DETECT_SIGMA x its error (smoothed over LIMIT_REGION_SMOOTH neighbouring epochs).
    - Highlighted epochs: the snapshot epochs A, B, C (red rings and letters, both panels), and the two L+S pairs
      closest in time with Stokes I detected in both, used for the broad-band spectrum (D, E: blue ellipses).

Usage (from this directory):  python3 plot_light_curve.py      -> ../plots/light_curve.{pdf,png}
"""

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects, transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import offset_copy

from style import (FIG_WIDTH_WIDE_IN, MARKER_EDGE_COLOUR, MARKER_EDGE_WIDTH, ERROR_COLOUR, ERRORBAR_WIDTH,
                   AXIS_LINEWIDTH, TICK_MAJOR, TICK_MINOR, setup_style, style_axis, save_figure)

# =================================================================
# SETTINGS
# =================================================================

DATA = '../observations/mfs_epochs.csv'
OUTPUT_STEM = '../plots/light_curve'
DETECT_SIGMA = 3.0
SNAPSHOT_EPOCHS = {'A': '1698492680', 'B': '1734161776', 'C': '1738383070'}   # Epoch letter: observation identifier
BROADBAND_LETTERS = ('D', 'E')   # The L+S pairs closest in time: one letter per pair, in time order

BAND_COLOURS = {'L': 'C0', 'S': 'C2'}
BAND_MARKERS = {'L': 'o', 'S': 's'}
BAND_LINESTYLES = {'L': '--', 'S': '-'}
BAND_LABELS = {'L': 'L-band (1.28 GHz)', 'S': 'S-band (2.6-3.1 GHz)'}
BAND_ZORDER = {'L': 0.0, 'S': 10.0}   # S-band drawn above L-band
MARKER_SIZE = 5.0
MARKER_SCALE = {'s': 0.85}    # Squares look larger than circles at the same size
HATCH = '/' * 8
LIMIT_MARKER_SCALE = 0.75
LIMIT_ALPHA = 0.5
LIMIT_REGION_ALPHA = 0.25
LIMIT_REGION_SMOOTH = 3
LIMIT_REGION_LINEWIDTH = 0.6
CONNECT_LINEWIDTH = 0.8
ARROW_LENGTH_PT = 13.5
V_FRAC_YLIM = (-110.0, 110.0)
MJD_TICK_SPACING = 100
HIGHLIGHT = {'snapshot': 'red', 'broadband': 'C0'}   # Ring / ellipse and letter colours
RING_SIZE = 11                # Snapshot rings: diameter (points)
RING_WIDTH = 1.2
PAIR_PAD_PT = 6.5             # Broad-band ellipses: clearance around each point (points)


# =================================================================
# DATA
# =================================================================

def mjd_to_date(mjd):
    """UTC calendar date of an MJD."""
    return datetime(1858, 11, 17) + timedelta(days=float(mjd))


def stokes_i(d):
    """Stokes I (mJy) as (keep, limit, err, detected, sign, value); every epoch kept."""
    flux, err = d['I_mJy'], d['I_err_mJy']
    limit = np.maximum(flux + DETECT_SIGMA * err, DETECT_SIGMA * err)
    return np.ones(len(flux), bool), limit, err, d['I_detected'] == 1, np.ones(len(flux)), flux


def circular_fraction(d):
    """V/I (%) as (keep, limit, err, detected, sign, value): kept where Stokes I is detected; detected = Stokes V."""
    detected = np.abs(d['V_mJy']) / d['V_err_mJy'] >= DETECT_SIGMA
    limit = 100 * DETECT_SIGMA * d['V_err_mJy'] / d['I_mJy']
    return (d['I_detected'] == 1, limit, d['V_I_err_pct'], detected, np.where(d['V_mJy'] < 0, -1.0, 1.0),
            d['V_I_pct'])


def broadband_pairs(data):
    """
    The len(BROADBAND_LETTERS) L+S pairs closest in time, Stokes I detected in both: each S-band epoch with its
    nearest L-band epoch, each L-band epoch used once; returned in time order as [(L index, S index)].
    """
    l_band, s_band = data['L'], data['S']
    candidates = []
    for k in range(len(s_band['mjd_mid'])):
        j = int(np.argmin(np.abs(l_band['mjd_mid'] - s_band['mjd_mid'][k])))
        if s_band['I_detected'][k] and l_band['I_detected'][j]:
            candidates.append((abs(s_band['mjd_mid'][k] - l_band['mjd_mid'][j]), j, k))
    pairs, used = [], set()
    for _, j, k in sorted(candidates):   # Closest first
        if j not in used:
            used.add(j)
            pairs.append((j, k))
    return sorted(pairs[:len(BROADBAND_LETTERS)], key=lambda p: l_band['mjd_mid'][p[0]])


# =================================================================
# PLOTTING
# =================================================================

def draw_markers(ax, x, y, marker, colour, hatched, zorder, alpha=1.0):
    """Black-edged markers, filled in `colour` or (hatched) hatched in `colour` on white."""
    size = (MARKER_SIZE * MARKER_SCALE.get(marker, 1.0)) ** 2
    if not hatched:
        ax.scatter(x, y, s=size, marker=marker, facecolors=colour, edgecolors=MARKER_EDGE_COLOUR,
                   linewidths=MARKER_EDGE_WIDTH, zorder=zorder, alpha=alpha)
        return
    size *= LIMIT_MARKER_SCALE ** 2
    for k, (xi, yi) in enumerate(zip(x, y)):   # One at a time, so each white face covers the borders beneath it
        z = zorder + k * 1e-3
        ax.scatter(xi, yi, s=size, marker=marker, facecolors='white', edgecolors=colour, hatch=HATCH, linewidths=0,
                   zorder=z, alpha=alpha)
        ax.scatter(xi, yi, s=size, marker=marker, facecolors='none', edgecolors=MARKER_EDGE_COLOUR,
                   linewidths=MARKER_EDGE_WIDTH, zorder=z + 5e-4, alpha=alpha)


def draw_arrows(ax, x, y, direction, zorder, alpha=1.0):
    """Black arrows ARROW_LENGTH_PT long from each point, down (direction -1) or up (+1)."""
    for xi, yi, d in zip(x, y, np.broadcast_to(direction, np.shape(x))):
        head = offset_copy(ax.transData, fig=ax.figure, y=d * ARROW_LENGTH_PT, units='points')
        ax.annotate('', xy=(xi, yi), xycoords=head, xytext=(xi, yi), textcoords='data', zorder=zorder,
                    arrowprops={'arrowstyle': '-|>', 'color': ERROR_COLOUR, 'lw': 0.8, 'mutation_scale': 9,
                                'shrinkA': 0, 'shrinkB': 0, 'alpha': alpha})


def smooth(values):
    """Running mean over LIMIT_REGION_SMOOTH neighbouring points, shrinking at the ends."""
    if LIMIT_REGION_SMOOTH <= 1 or len(values) < 2:
        return values
    kernel = np.ones(LIMIT_REGION_SMOOTH)
    return np.convolve(values, kernel, mode='same') / np.convolve(np.ones_like(values), kernel, mode='same')


def plot_quantity(ax, d, band, quantity, limit_region=False):
    """
    One band's points of `quantity`: detections with error bars, joined in time order; limits as hatched markers
    with arrows, or (limit_region) a shaded region spanning the measured value +/- DETECT_SIGMA x err.
    """
    keep, limit, err, detected, sign, value = quantity(d)
    y = np.where(detected, value, sign * limit)   # Limits drawn at +/- the limit, signed as the measured value
    mjd, y, err, detected, sign, value = (np.asarray(a)[keep] for a in (d['mjd_mid'], y, err, detected, sign, value))
    marker, colour, dz = BAND_MARKERS[band], BAND_COLOURS[band], BAND_ZORDER[band]

    if limit_region:
        lim = ~detected
        lower, upper = smooth(value[lim] - DETECT_SIGMA * err[lim]), smooth(value[lim] + DETECT_SIGMA * err[lim])
        ax.fill_between(mjd[lim], lower, upper, color=colour, alpha=LIMIT_REGION_ALPHA, lw=0, zorder=0.5 + dz)
        for edge in (lower, upper):
            ax.plot(mjd[lim], edge, color=colour, ls=BAND_LINESTYLES[band], lw=LIMIT_REGION_LINEWIDTH, zorder=0.6 + dz)
        ax.plot(mjd[detected], y[detected], color='black', ls=BAND_LINESTYLES[band], lw=CONNECT_LINEWIDTH,
                zorder=1 + dz)
    else:
        ax.plot(mjd, y, color='black', ls=BAND_LINESTYLES[band], lw=CONNECT_LINEWIDTH, zorder=1 + dz)
        draw_arrows(ax, mjd[~detected], y[~detected], -sign[~detected], zorder=2 + dz, alpha=LIMIT_ALPHA)
        draw_markers(ax, mjd[~detected], y[~detected], marker, colour, hatched=True, zorder=3 + dz, alpha=LIMIT_ALPHA)
    ax.errorbar(mjd[detected], y[detected], yerr=err[detected], fmt='none', ecolor=ERROR_COLOUR,
                elinewidth=ERRORBAR_WIDTH, capsize=0, zorder=4 + dz)
    draw_markers(ax, mjd[detected], y[detected], marker, colour, hatched=False, zorder=5 + dz)


def point(d, k, quantity):
    """(x, y) where row k of `quantity` is drawn, or None if it is not drawn."""
    keep, limit, _, detected, sign, value = (np.asarray(a)[k] for a in quantity(d))
    return (d['mjd_mid'][k], value if detected else sign * limit) if keep else None


def label(ax, letter, x, y, offset_pt, colour, above=False):
    """A bold letter with a white outline, offset_pt to the right of (or above) the point."""
    xytext, ha, va = ((0, offset_pt), 'center', 'baseline') if above else ((offset_pt, 0), 'left', 'center')
    ax.annotate(letter, xy=(x, y), xytext=xytext, textcoords='offset points', ha=ha, va=va, color=colour,
                fontweight='bold', zorder=100,
                path_effects=[patheffects.withStroke(linewidth=3.0, foreground='white')])


def enclose_pair(fig, ax, letter, points):
    """One open ellipse around two data points (drawn in inches, so its shape ignores the log axis), letter above."""
    disp = ax.transData.transform(np.array(points))
    centre = ax.transData.inverted().transform(disp.mean(axis=0))
    delta_in = (disp[1] - disp[0]) / fig.dpi
    a, b = 0.5 * np.hypot(*delta_in) + PAIR_PAD_PT / 72, PAIR_PAD_PT / 72
    angle = np.degrees(np.arctan2(delta_in[1], delta_in[0]))
    trans = fig.dpi_scale_trans + transforms.ScaledTranslation(centre[0], centre[1], ax.transData)
    ax.add_patch(Ellipse((0, 0), 2 * a, 2 * b, angle=angle, transform=trans, facecolor='none',
                         edgecolor=HIGHLIGHT['broadband'], lw=RING_WIDTH, zorder=31))
    top_in = np.hypot(a * np.sin(np.radians(angle)), b * np.cos(np.radians(angle)))   # Rotated half-height
    label(ax, letter, *centre, top_in * 72 + 0.5, HIGHLIGHT['broadband'], above=True)


def make_figure(data):
    setup_style()
    plt.rcParams['hatch.linewidth'] = 0.6
    fig, (ax_i, ax_v) = plt.subplots(2, 1, figsize=(FIG_WIDTH_WIDE_IN, 4.6), sharex=True,
                                     gridspec_kw={'height_ratios': (2.0, 1.0), 'hspace': 0.05})
    for band, d in data.items():
        plot_quantity(ax_i, d, band, stokes_i)
        plot_quantity(ax_v, d, band, circular_fraction, limit_region=True)

    # Snapshot epochs: red ring and letter beside the L-band point, in both panels
    for letter, code in SNAPSHOT_EPOCHS.items():
        rows = np.flatnonzero(data['L']['epoch_code'] == code)
        for ax, quantity in ((ax_i, stokes_i), (ax_v, circular_fraction)):
            xy = point(data['L'], rows[0], quantity) if len(rows) else None
            if xy is not None:
                ax.plot(*xy, marker='o', ls='', ms=RING_SIZE, mfc='none', mec=HIGHLIGHT['snapshot'], mew=RING_WIDTH,
                        zorder=30)
                label(ax, letter, *xy, 8, HIGHLIGHT['snapshot'])

    ax_i.set_yscale('log')
    ax_v.axhline(0.0, color='black', lw=0.8, zorder=0)
    ax_v.set_ylim(*V_FRAC_YLIM)
    style_axis(ax_i, log_y=True)
    style_axis(ax_v)
    ax_v.xaxis.set_major_locator(MultipleLocator(MJD_TICK_SPACING))
    ax_i.tick_params(labelbottom=False)
    ax_i.set_ylabel(r'Stokes $I$ (mJy)')
    ax_v.set_ylabel(r'$V/I$ (%)')
    ax_v.set_xlabel('MJD')
    fig.align_ylabels((ax_i, ax_v))

    # Broad-band pairs (Stokes I panel): drawn once the axis limits are fixed
    ax_i.set_xlim(ax_i.get_xlim())
    ax_i.set_ylim(ax_i.get_ylim())
    for letter, (j, k) in zip(BROADBAND_LETTERS, broadband_pairs(data)):
        enclose_pair(fig, ax_i, letter, [point(data['L'], j, stokes_i), point(data['S'], k, stokes_i)])

    # Top axis: calendar dates (UTC) at the MJD ticks
    ax_i.tick_params(which='both', top=False)
    ax_date = ax_i.secondary_xaxis('top')
    ax_date.xaxis.set_major_locator(ax_i.xaxis.get_major_locator())
    ax_date.xaxis.set_minor_locator(ax_i.xaxis.get_minor_locator())
    ax_date.xaxis.set_major_formatter(FuncFormatter(lambda mjd, _: mjd_to_date(mjd).strftime('%Y-%m-%d')))
    ax_date.tick_params(which='both', direction='in')
    ax_date.tick_params(which='major', **TICK_MAJOR, labelsize=8, labelrotation=15)
    ax_date.tick_params(which='minor', **TICK_MINOR)
    plt.setp(ax_date.get_xticklabels(), ha='left', rotation_mode='anchor')
    ax_date.spines['top'].set_linewidth(AXIS_LINEWIDTH)
    ax_date.set_xlabel('Date (UTC)')

    # Legend: boxed, just above the date label
    fig.canvas.draw()
    top = fig.transFigure.inverted().transform(ax_date.xaxis.label.get_window_extent().get_points())[1, 1]
    handles = [Line2D([0], [0], marker=BAND_MARKERS[b], ls=BAND_LINESTYLES[b], color='black', lw=CONNECT_LINEWIDTH,
                      ms=MARKER_SIZE * MARKER_SCALE.get(BAND_MARKERS[b], 1.0), mfc=BAND_COLOURS[b],
                      mec=MARKER_EDGE_COLOUR, mew=MARKER_EDGE_WIDTH, label=BAND_LABELS[b]) for b in data]
    handles += [Patch(facecolor='grey', edgecolor='black', label=rf'$\geq {DETECT_SIGMA:g}\sigma$'),
                Patch(facecolor='white', edgecolor='black', hatch=HATCH, alpha=LIMIT_ALPHA,
                      label=rf'$< {DETECT_SIGMA:g}\sigma$ (limit)')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, top + 4 / 72 / fig.get_figheight()),
               ncol=len(handles), frameon=True, fancybox=False, edgecolor='black', framealpha=1.0,
               handlelength=2.6, columnspacing=1.2)
    return fig


def main():
    table = pd.read_csv(DATA, comment='#', dtype={'epoch_code': str})
    data = {band: {c: table.loc[table['band'] == band, c].to_numpy() for c in table.columns}
            for band in BAND_COLOURS}   # Per band, in time order, as numpy arrays
    os.makedirs(os.path.dirname(OUTPUT_STEM), exist_ok=True)
    save_figure(make_figure(data), OUTPUT_STEM)


if __name__ == '__main__':
    main()
