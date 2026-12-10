#!/usr/bin/env python3
"""
Bayesian (PyMC) power-law fits to the target's in-band MeerKAT L-band spectra in ../observations/spectra/, as in the
paper:
    - each snapshot epoch's full-observation spectrum, with EPOCH_MODELS (A a broken power law, B and C single);
    - every snapshot of SNAPSHOT_EPOCH brighter than SNAPSHOT_MIN_FLUX_MJY (full-observation Stokes I of the
      snapshot), in the one continuous run around the brightest, with a broken power law.

Models: spectral_model.py. Each broken power law is fitted twice, with and without a flat floor S_floor; the floor is
kept only if a likelihood-ratio test prefers it (Delta chi^2 = 2 Delta ln L_max, 1 dof, p halved as S_floor = 0 sits
on its prior's edge; floor if p < FLOOR_TEST_P). Likelihood: Student-t (STUDENT_T_NU degrees of freedom, so outlying
channels are down-weighted) on each channel's error with a fitted systematic noise sigma_sys added in quadrature.
Channels flagged 'clipped' in the spectra tables (error outliers) are left out, as in the paper.

Outputs:
    ../results/fits/<name>_<floor|nofloor>.npz   posterior draws of every fit (reused if present: LOAD_CACHE)
    ../results/spectral_fits.csv                 every spectrum's preferred fit: medians, 16/84% errors, chi^2,
                                                 floor test and the mean V/I over channels with I >= DETECT_SIGMA
    ../plots/spectra/spectrum_<name>.{pdf,png}   as the paper: Stokes I with the total error (channel + sigma_sys,
                                                 capped bars), the preferred fit's median (black) and 16-84% band
                                                 (blue), nu_br (dotted, blue band), the floor and the power law alone
                                                 (dashed) and, where the floor is preferred, the plain broken power
                                                 law (dotted); chi = (data - model) / full sigma (channel error and
                                                 sigma_sys in quadrature); V/I of every channel (Monte Carlo, full
                                                 Stokes I sigma) with the mean V/I (dashed, blue band). One frequency
                                                 range for all; the snapshots share one Stokes I range (from
                                                 SNAPSHOT_FLUX_FLOOR_MJY), one V/I range and one chi range.
    ../plots/spectra/evolution_<epoch>.{pdf,png} the snapshot fits against time (grey: floor preferred)

Usage (from this directory, in an environment with pymc and nutpie):  python3 fit_spectra.py
"""

import os

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from style import (ERROR_COLOUR, ERRORBAR_WIDTH, FIG_WIDTH_IN, setup_style, style_axis, save_figure,
                   frequency_range, format_frequency_axis)
from spectral_model import NU_REF_GHZ, FIT_DIR, RESULTS_TABLE, model_flux

# =================================================================
# SETTINGS
# =================================================================

DATA_DIR = '../observations'
PLOT_DIR = '../plots/spectra'

EPOCH_MODELS = {'A': 'broken', 'B': 'single', 'C': 'single'}   # Full-observation spectra
SNAPSHOT_EPOCH = 'A'          # Epoch whose snapshots are fitted (None = none)
SNAPSHOT_MIN_FLUX_MJY = 3.0   # ... those with Stokes I above this, in the continuous run around the brightest
SNAPSHOT_MODEL = 'broken'

PRIORS = {                    # (lower, upper) = uniform; dict = truncated Gaussian; log10_S: S in mJy
    'broken': {'log10_S': (-2.0, 2.0), 'nu_br': {'mu': 1.05, 'sigma': 0.2, 'lower': 0.856, 'upper': 1.712},
               'alpha1': (-5.0, 3.0), 'alpha2': (-13.0, -2.0)},
    'single': {'log10_S': (-2.0, 2.0), 'alpha': (-10.0, 10.0)},
}
PARAMS = ('S', 'nu_br', 'alpha1', 'alpha2', 'alpha', 'floor', 'sys')   # Results-table order
FLOOR_MAX_MJY = 10.0          # S_floor prior: uniform from 0 to this
FLOOR_TEST_P = 0.0027         # Floor kept if the likelihood-ratio test gives p below this (3 sigma)
SYS_SCALE_MJY = 0.5           # sigma_sys prior: half-normal of this scale ...
SYS_MAX_MJY = 2.0             # ... truncated at this
STUDENT_T_NU = 4.0
DETECT_SIGMA = 3.0            # Mean V/I over channels with I / err at least this

DRAWS, TUNE, CHAINS = 2000, 1000, 4
SAMPLER = 'nutpie'            # NUTS sampler, as the paper (pip install nutpie); 'pymc' = PyMC's own, slower
LOAD_CACHE = True             # Reuse saved draws in FIT_DIR (delete them after changing the settings above)
SEED = 20231028
N_CURVES = 300                # Posterior draws for the model band
N_MC = 10_000                 # Monte Carlo draws for each channel's V/I

# Spectrum plots
SNAPSHOT_FLUX_FLOOR_MJY = 1.0 # Snapshots: one shared Stokes I range, from this ...
FLUX_TOP_PAD = 1.3 ** 2       # ... to the brightest detected channel or median model x this (all spectra)
FLUX_YMIN_MJY = 0.5           # Full observations: bottom at this, or lower for a fainter spectrum (/ FLUX_PAD) ...
FLUX_PAD = 1.3
EPOCH_FLUX_MIN_RANGE = 100.0  # ... and spanning at least this factor
CP_PAD = 0.10                 # V/I range: the I-detected channels' V/I and the mean, padded by this fraction
CP_YLIM = (-110.0, 110.0)     # ... or this if no channel is detected
HEIGHT_RATIOS = (1.0, 0.33, 1.0)   # Stokes I : residuals : V/I
MARKER_SIZE = 5.0
SYS_CAPSIZE = 2.0             # Total-error bars are capped
FIT_ZORDER = 10

LABELS = {'S': r'$S_{\nu_\mathrm{br}}$ (mJy)', 'nu_br': r'$\nu_\mathrm{br}$ (GHz)', 'alpha1': r'$\alpha_1$',
          'alpha2': r'$\alpha_2$', 'floor': r'$S_\mathrm{floor}$ (mJy)'}


# =================================================================
# DATA
# =================================================================

def read(path):
    return pd.read_csv(path, comment='#')


def unclipped(spec):
    """The spectrum without the channels flagged 'clipped' (error outliers), by frequency."""
    return spec[spec['clipped'] == 0].sort_values('freq_GHz').reset_index(drop=True)


def snapshot_run(snaps):
    """Snapshot indices above SNAPSHOT_MIN_FLUX_MJY in the one continuous run (consecutive indices) around the peak."""
    above = snaps.loc[snaps['I_mJy'] > SNAPSHOT_MIN_FLUX_MJY, 'snapshot'].to_numpy()
    peak = int(snaps.loc[snaps['I_mJy'].idxmax(), 'snapshot'])
    runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
    return next(run for run in runs if peak in run)


def load_spectra():
    """[{name, epoch, snapshot (-1 = full observation), mjd, mfs_I, model, spec}] of every spectrum to fit."""
    full = read(f'{DATA_DIR}/snapshots/full_observations.csv').set_index('epoch')
    spectra = [{'name': f'{e}_full', 'epoch': e, 'snapshot': -1, 'mjd': full.loc[e, 'mjd_mid'],
                'mfs_I': full.loc[e, 'I_mJy'], 'model': model,
                'spec': unclipped(read(f'{DATA_DIR}/spectra/spectrum_{e}_full.csv'))}
               for e, model in EPOCH_MODELS.items()]
    if SNAPSHOT_EPOCH is not None:
        snaps = read(f'{DATA_DIR}/snapshots/snapshots_{SNAPSHOT_EPOCH}.csv').set_index('snapshot', drop=False)
        channels = read(f'{DATA_DIR}/spectra/spectra_{SNAPSHOT_EPOCH}_snapshots.csv')
        run = snapshot_run(snaps)
        print(f"{SNAPSHOT_EPOCH}: fitting {len(run)} snapshots (t{run[0]:04d}-t{run[-1]:04d}) above "
              f"{SNAPSHOT_MIN_FLUX_MJY:g} mJy")
        spectra += [{'name': f'{SNAPSHOT_EPOCH}_t{k:04d}', 'epoch': SNAPSHOT_EPOCH, 'snapshot': int(k),
                     'mjd': snaps.loc[k, 'mjd_mid'], 'mfs_I': snaps.loc[k, 'I_mJy'], 'model': SNAPSHOT_MODEL,
                     'spec': unclipped(channels[channels['snapshot'] == k])} for k in run]
    return spectra


# =================================================================
# FITTING
# =================================================================

def sample(spec, model, floor):
    """Posterior draws {parameter: 1-D array, chains together}, with 'rhat' (largest R-hat) and 'divergences'."""
    freq = pt.as_tensor_variable(spec['freq_GHz'].to_numpy())
    flux, err = spec['I_mJy'].to_numpy(), spec['I_err_mJy'].to_numpy()
    prior = PRIORS[model]
    with pm.Model():
        s = 10.0 ** pm.Uniform('log10_S', lower=prior['log10_S'][0], upper=prior['log10_S'][1])
        p = {name: pm.TruncatedNormal(name, **v) if isinstance(v, dict) else pm.Uniform(name, lower=v[0], upper=v[1])
             for name, v in prior.items() if name != 'log10_S'}
        if model == 'broken':
            ratio = freq / p['nu_br']
            mu = s * pt.switch(pt.le(freq, p['nu_br']), ratio ** p['alpha1'], ratio ** p['alpha2'])
        else:
            mu = s * (freq / NU_REF_GHZ) ** p['alpha']
        if floor:   # Flat component: the same flux density at every frequency
            mu = mu + pm.Uniform('floor', lower=0.0, upper=FLOOR_MAX_MJY)
        sys = pm.TruncatedNormal('sys', mu=0.0, sigma=SYS_SCALE_MJY, lower=0.0, upper=SYS_MAX_MJY)   # Half-normal
        pm.StudentT('obs', nu=STUDENT_T_NU, mu=mu, sigma=pt.sqrt(err ** 2 + sys ** 2), observed=flux)
        idata = pm.sample(DRAWS, tune=TUNE, chains=CHAINS, random_seed=SEED, progressbar=False, nuts_sampler=SAMPLER)
    chains = {name: np.asarray(idata.posterior[name].values) for name in idata.posterior.data_vars}   # (chain, draw)
    draws = {name: values.ravel() for name, values in chains.items()}
    draws['S'] = 10.0 ** draws.pop('log10_S')
    draws['rhat'] = np.array(max(rhat(values) for values in chains.values()))
    draws['divergences'] = np.array(int(np.asarray(idata.sample_stats['diverging'].values).sum()))
    return draws


def rhat(chains):
    """
    Rank-normalised split R-hat (Vehtari et al. 2021) of one parameter's (chain, draw) samples: the larger of the
    bulk and tail values. Below 1.01 = converged.
    """
    def split_rhat(x):
        half = x.shape[1] // 2
        x = np.concatenate([x[:, :half], x[:, half:2 * half]])   # Each chain split in two
        n = x.shape[1]
        within = x.var(axis=1, ddof=1).mean()
        between = n * x.mean(axis=1).var(ddof=1)
        return np.sqrt(((n - 1) / n * within + between / n) / within)

    def rank_normalise(x):
        ranks = stats.rankdata(x, axis=None).reshape(x.shape)
        return stats.norm.ppf((ranks - 0.375) / (x.size + 0.25))

    return max(split_rhat(rank_normalise(chains)), split_rhat(rank_normalise(np.abs(chains - np.median(chains)))))


def fit(item, floor):
    """The draws of one fit and their file name: loaded from FIT_DIR (LOAD_CACHE), or sampled and saved there."""
    path = f"{FIT_DIR}/{item['name']}_{'floor' if floor else 'nofloor'}.npz"
    if LOAD_CACHE and os.path.exists(path):
        with np.load(path) as d:
            return {k: d[k] for k in d.files}, os.path.basename(path)
    draws = sample(item['spec'], item['model'], floor)
    np.savez(path, **draws)
    return draws, os.path.basename(path)


def params_of(draws):
    """The fitted parameters among the draws (not the diagnostics)."""
    return {k: v for k, v in draws.items() if k in PARAMS}


def max_log_likelihood(spec, model, draws):
    """Highest log-likelihood over the draws (approximately the maximum likelihood), for the floor test."""
    p = {k: v[:, None] for k, v in params_of(draws).items()}
    sigma = np.sqrt(spec['I_err_mJy'].to_numpy() ** 2 + p['sys'] ** 2)
    z = (spec['I_mJy'].to_numpy() - model_flux(model, spec['freq_GHz'].to_numpy()[None, :], p)) / sigma
    return float(np.max(np.sum(stats.t.logpdf(z, STUDENT_T_NU) - np.log(sigma), axis=1)))


def preferred_fit(item):
    """
    The preferred fit: (draws, file name, Delta chi^2, p, plain draws if the floor was preferred else None). A broken
    power law is fitted with and without the floor, and the floor kept if the likelihood-ratio test prefers it.
    """
    plain, plain_file = fit(item, floor=False)
    if item['model'] != 'broken':
        return plain, plain_file, np.nan, np.nan, None
    floor, floor_file = fit(item, floor=True)
    dchi2 = max(2 * (max_log_likelihood(item['spec'], 'broken', floor)
                     - max_log_likelihood(item['spec'], 'broken', plain)), 0.0)   # Sampling noise can dip below 0
    p = 0.5 * stats.chi2.sf(dchi2, 1)   # Halved: S_floor = 0 is on its prior's edge
    return (floor, floor_file, dchi2, p, plain) if p < FLOOR_TEST_P else (plain, plain_file, dchi2, p, None)


def curves(model, draws, freq, rng):
    """Model Stokes I of N_CURVES joint posterior draws (parameter correlations kept) at freq: (N_CURVES, len(freq))."""
    p = params_of(draws)
    idx = rng.integers(0, len(p['S']), N_CURVES)
    return model_flux(model, freq[None, :], {k: v[idx, None] for k, v in p.items()}), {k: v[idx, None] for k, v
                                                                                       in p.items()}


def summarise(item, draws, rng, grid):
    """
    On the frequency grid: the 16/50/84% model band (and, with a floor, the power law alone); at the channels: the
    median model, the median sigma_sys, the total error, residuals in total-error units, chi^2 and dof.
    """
    spec, model = item['spec'], item['model']
    freq = spec['freq_GHz'].to_numpy()
    on_grid, sample_p = curves(model, draws, grid, rng)
    at_data = np.median(model_flux(model, freq[None, :], sample_p), axis=0)
    sys = float(np.median(draws['sys']))
    total = np.sqrt(spec['I_err_mJy'].to_numpy() ** 2 + sys ** 2)
    residual = (spec['I_mJy'].to_numpy() - at_data) / total
    out = {'band': np.percentile(on_grid, (16, 50, 84), axis=0), 'at_data': at_data, 'sys': sys, 'total': total,
           'chi2': float(np.sum(residual ** 2)), 'dof': len(freq) - len(params_of(draws))}
    if 'floor' in draws:   # The power-law component alone: the same draws without the floor
        out['component'] = np.median(model_flux(model, grid[None, :],
                                                {k: v for k, v in sample_p.items() if k != 'floor'}), axis=0)
    return out


def circular_fraction(spec, rng, i_err=None, use=None):
    """
    V/I (%) per channel (use; default I >= DETECT_SIGMA x err): Monte Carlo median and 16/84% errors, drawing Stokes I
    with i_err (default the channel errors); and the inverse-variance weighted mean and its error over those channels.
    """
    i_err = spec['I_err_mJy'].to_numpy() if i_err is None else i_err
    use = (spec['I_mJy'] / spec['I_err_mJy'] >= DETECT_SIGMA).to_numpy() if use is None else use
    i = rng.normal(spec['I_mJy'].to_numpy()[use], i_err[use], (N_MC, use.sum()))
    v = rng.normal(spec['V_mJy'].to_numpy()[use], spec['V_err_mJy'].to_numpy()[use], (N_MC, use.sum()))
    lo, med, hi = np.percentile(100 * v / i, (16, 50, 84), axis=0)
    weight = 1 / (0.5 * (hi - lo)) ** 2
    wavg, werr = (np.sum(weight * med) / np.sum(weight), 1 / np.sqrt(np.sum(weight))) if use.sum() else (np.nan,) * 2
    return {'use': use, 'med': med, 'err': (med - lo, hi - med), 'wavg': wavg, 'werr': werr}


# =================================================================
# PLOTTING
# =================================================================

def flux_top(item, summary):
    """The brightest detected channel or median model of one spectrum."""
    spec = item['spec']
    detected = spec['I_mJy'][spec['I_mJy'] / spec['I_err_mJy'] >= DETECT_SIGMA]
    return max(detected.max() if len(detected) else 0.0, summary['band'][1].max())


def flux_range(item, summary):
    """A full-observation spectrum's Stokes I range: FLUX_YMIN_MJY (lower if fainter) up, at least EPOCH_FLUX_MIN_RANGE."""
    spec = item['spec']
    detected = spec['I_mJy'][spec['I_mJy'] / spec['I_err_mJy'] >= DETECT_SIGMA]
    bottoms = np.concatenate([detected, summary['band'][0]])
    bottoms = bottoms[bottoms > 0]
    top = flux_top(item, summary) * FLUX_TOP_PAD
    bottom = min(FLUX_YMIN_MJY, bottoms.min() / FLUX_PAD) if len(bottoms) else FLUX_YMIN_MJY
    return min(bottom, top / EPOCH_FLUX_MIN_RANGE), top


def cp_range(cp_all, cp):
    """V/I range: the I-detected channels' Monte Carlo medians, the mean +/- its error and zero, padded by CP_PAD."""
    if not cp['use'].any():
        return CP_YLIM
    values = [0.0, *cp_all['med'][cp['use']]]
    if np.isfinite(cp['wavg']):
        values += [cp['wavg'] - cp['werr'], cp['wavg'] + cp['werr']]
    lo, hi = np.nanmin(values), np.nanmax(values)
    return lo - CP_PAD * (hi - lo), hi + CP_PAD * (hi - lo)


def data_points(ax, x, y, yerr, capped):
    """C0 circles with black edges; black error bars (capped for the total error)."""
    ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor=ERROR_COLOUR, elinewidth=ERRORBAR_WIDTH,
                capsize=SYS_CAPSIZE if capped else 0, capthick=ERRORBAR_WIDTH, zorder=2)
    ax.plot(x, y, marker='o', ls='', ms=MARKER_SIZE, mfc='C0', mec='black', mew=0.6, zorder=4)


def chi_limit(item, summary):
    """The largest |chi| of one spectrum (full sigma: channel + sigma_sys; at least 3): the axis spans +/- 1.1 x this."""
    chi = (item['spec']['I_mJy'].to_numpy() - summary['at_data']) / summary['total']
    return max(np.nanmax(np.abs(chi)), 3.0)


def plot_spectrum(item, draws, plain, summary, cp, cp_all, grid, xlim, flux_ylim, cp_ylim, chi_lim, rng):
    """
    One spectrum as the paper: Stokes I with the fit, chi = (data - model) / error, and V/I (see the module
    docstring), on the given Stokes I, V/I and chi (+/- chi_lim) ranges.
    """
    spec = item['spec']
    freq = spec['freq_GHz'].to_numpy()
    fig, (ax_i, ax_r, ax_v) = plt.subplots(3, 1, sharex=True, gridspec_kw={'hspace': 0.05,
                                                                           'height_ratios': HEIGHT_RATIOS},
                                           figsize=(FIG_WIDTH_IN, 4.2 * sum(HEIGHT_RATIOS) / 2))

    # Stokes I: the fit (blue band, black median), nu_br and the floor, then the data with the total error
    lo, med, hi = summary['band']
    ax_i.fill_between(grid, lo, hi, color='C0', alpha=0.3, lw=0, zorder=FIT_ZORDER)
    ax_i.plot(grid, med, color='black', lw=1.0, zorder=FIT_ZORDER + 1)
    if plain is not None:   # Floor preferred: the plain broken power law's median, dotted
        ax_i.plot(grid, np.median(curves(item['model'], plain, grid, rng)[0], axis=0), color='black', ls=':', lw=1.0,
                  zorder=FIT_ZORDER + 2)
    if 'nu_br' in draws:
        nu_lo, nu, nu_hi = np.percentile(draws['nu_br'], (16, 50, 84))
        for ax in (ax_i, ax_r, ax_v):
            ax.axvspan(nu_lo, nu_hi, color='C0', alpha=0.15, lw=0, zorder=FIT_ZORDER)
            ax.axvline(nu, color='black', ls=':', lw=0.8, zorder=FIT_ZORDER + 1)
    if 'floor' in draws:   # The floor (dashed, blue band) and the power law alone (dashed)
        f_lo, f_mid, f_hi = np.percentile(draws['floor'], (16, 50, 84))
        ax_i.axhspan(f_lo, f_hi, color='C0', alpha=0.3, lw=0, zorder=FIT_ZORDER)
        ax_i.axhline(f_mid, color='black', ls='--', lw=0.8, zorder=FIT_ZORDER + 1)
        ax_i.plot(grid, summary['component'], color='black', ls='--', lw=0.8, zorder=FIT_ZORDER + 1)
    data_points(ax_i, freq, spec['I_mJy'], summary['total'], capped=True)
    ax_i.set_xscale('log')
    ax_i.set_yscale('log')
    ax_i.set_ylim(*flux_ylim)

    # chi = (data - median model) / full sigma (channel error and sigma_sys in quadrature)
    chi = (spec['I_mJy'].to_numpy() - summary['at_data']) / summary['total']
    ax_r.plot(freq, chi, marker='.', ls='', ms=5, color='black', zorder=3)
    ax_r.axhline(0.0, color='black', lw=0.8, zorder=0)
    for level in (-3, 3):
        ax_r.axhline(level, color='black', ls=':', lw=0.6, zorder=0)
    ax_r.set_ylim(-1.1 * chi_lim, 1.1 * chi_lim)

    # V/I of every channel (total Stokes I error), and the mean over the I-detected channels
    if np.isfinite(cp['wavg']):
        ax_v.axhspan(cp['wavg'] - cp['werr'], cp['wavg'] + cp['werr'], color='C0', alpha=0.3, lw=0, zorder=FIT_ZORDER)
        ax_v.axhline(cp['wavg'], color='black', ls='--', lw=1.0, zorder=FIT_ZORDER + 1)
    data_points(ax_v, freq, cp_all['med'], cp_all['err'], capped=True)
    ax_v.axhline(0.0, color='black', lw=0.8, zorder=0)
    ax_v.set_ylim(*cp_ylim)

    for ax in (ax_i, ax_r, ax_v):
        style_axis(ax, log_x=True, log_y=ax is ax_i)
        format_frequency_axis(ax, xlim)   # After style_axis: one frequency range for every spectrum
    ax_i.set_ylabel(r'Stokes $I$ (mJy)')
    ax_r.set_ylabel(r'$\chi$')
    ax_v.set_ylabel(r'$V/I$ (%)')
    ax_v.set_xlabel('Frequency (GHz)')
    fig.align_ylabels((ax_i, ax_r, ax_v))
    save_figure(fig, f"{PLOT_DIR}/spectrum_{item['name']}")


def points(ax, x, y, yerr, face='black', marker='o', ms=3, label=None):
    """Black error bars and black-edged markers."""
    ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor=ERROR_COLOUR, elinewidth=ERRORBAR_WIDTH, capsize=0, zorder=3)
    ax.plot(x, y, marker=marker, ls='', ms=ms, mfc=face, mec='black', mew=0.6, zorder=4, label=label)


def plot_evolution(rows, snaps):
    """
    The snapshot fits against time, five panels: S_br over the snapshots' Stokes I (blue), nu_br, alpha1 (filled) and
    alpha2 (open), S_floor, and the mean V/I. Grey: snapshots whose preferred fit has the floor.
    """
    t0 = snaps['mjd_mid'].iloc[0]
    minutes = (snaps['mjd_mid'] - t0).to_numpy() * 1440
    t = (rows['mjd_mid'].to_numpy() - t0) * 1440
    half = 0.5 * np.median(np.diff(minutes))   # Half a snapshot, for the floor shading

    def param(name):   # (times, medians, [-, +]) where the parameter was fitted
        has = rows[name].notna().to_numpy()
        return t[has], rows[name][has], [rows[f'{name}_lo'][has], rows[f'{name}_hi'][has]]

    fig, axes = plt.subplots(5, 1, figsize=(FIG_WIDTH_IN, 1.1 * 5), sharex=True, gridspec_kw={'hspace': 0.05})
    for ax in axes:
        for tf in t[rows['floor_fitted'].to_numpy() == 1]:
            ax.axvspan(tf - half, tf + half, color='0.85', lw=0, zorder=0)

    ax_s, ax_nu, ax_alpha, ax_floor, ax_cp = axes
    i, ie = snaps['I_mJy'].to_numpy(), snaps['I_err_mJy'].to_numpy()
    ax_s.fill_between(minutes, i - ie, i + ie, color='C0', alpha=0.25, lw=0, zorder=1)
    ax_s.plot(minutes, i, color='C0', alpha=0.5, lw=1.0, zorder=2, label=r'Snapshot $I$')
    points(ax_s, *param('S'), label=r'$S_{\nu_\mathrm{br}}$')
    ax_s.set_yscale('log')
    ax_s.legend(loc='upper right', fontsize=7)
    points(ax_nu, *param('nu_br'))
    points(ax_alpha, *param('alpha1'), label=LABELS['alpha1'])
    points(ax_alpha, *param('alpha2'), face='white', label=LABELS['alpha2'])
    ax_alpha.axhline(0.0, color='black', lw=0.6, ls=':')
    ax_alpha.legend(loc='lower right', fontsize=7)
    if rows['floor'].notna().any():
        points(ax_floor, *param('floor'))
    points(ax_cp, t, rows['cp_wavg'], rows['cp_werr'])

    for ax, label in zip(axes, (LABELS['S'], LABELS['nu_br'], r'$\alpha$', LABELS['floor'],
                                r'$\langle V/I \rangle$ (%)')):
        ax.set_ylabel(label)
        style_axis(ax, log_y=ax.get_yscale() == 'log')
    axes[-1].set_xlabel(f"Time since {snaps['t_mid_utc'].iloc[0][:16].replace('T', ' ')} UTC (min)")
    axes[-1].set_xlim(t.min() - 1, t.max() + 1)
    fig.align_ylabels(axes)
    save_figure(fig, f'{PLOT_DIR}/evolution_{SNAPSHOT_EPOCH}')


# =================================================================
# MAIN
# =================================================================

def main():
    setup_style()
    for path in (FIT_DIR, PLOT_DIR, os.path.dirname(RESULTS_TABLE)):
        os.makedirs(path, exist_ok=True)
    rng = np.random.default_rng(SEED)
    items = load_spectra()
    xlim = frequency_range(np.concatenate([item['spec']['freq_GHz'] for item in items]))   # Common to all spectra
    grid = np.geomspace(*xlim, 300)

    rows, fitted = [], []
    for item in items:
        draws, draws_file, dchi2, p_floor, plain = preferred_fit(item)
        summary = summarise(item, draws, rng, grid)
        cp = circular_fraction(item['spec'], rng)   # Channel errors, I-detected channels: the tabulated mean V/I
        row = {'name': item['name'], 'epoch': item['epoch'], 'snapshot': item['snapshot'], 'mjd_mid': item['mjd'],
               'mfs_I_mJy': item['mfs_I'], 'model': item['model'], 'floor_fitted': int('floor' in draws),
               'draws': draws_file, 'n_chan': len(item['spec'])}
        for name in PARAMS:   # Median and distances to the 16th / 84th percentiles (nan where not fitted)
            lo, mid, hi = np.percentile(draws[name], (16, 50, 84)) if name in draws else (np.nan,) * 3
            row.update({name: mid, f'{name}_lo': mid - lo, f'{name}_hi': hi - mid})
        row.update(chi2=summary['chi2'], dof=summary['dof'], rhat_max=float(draws['rhat']),
                   divergences=int(draws['divergences']), floor_dchi2=dchi2, floor_p=p_floor, cp_wavg=cp['wavg'],
                   cp_werr=cp['werr'])
        rows.append(row)
        print(f"{item['name']}: {item['model']}{' + floor' if 'floor' in draws else ''}, chi2 / dof "
              f"{summary['chi2']:.1f} / {summary['dof']}, sigma_sys {summary['sys']:.3f} mJy, R-hat max "
              f"{row['rhat_max']:.3f}, {row['divergences']} divergences"
              + (f", floor test Delta chi2 {dchi2:.2f} (p = {p_floor:.2g})" if np.isfinite(dchi2) else ''))
        cp_all = circular_fraction(item['spec'], np.random.default_rng(SEED), i_err=summary['total'],
                                   use=np.ones(len(item['spec']), bool))   # Every channel, total error: plotted
        fitted.append((item, draws, plain, summary, cp, cp_all))

    # Plots, once every fit is done. Each full observation has its own ranges; the snapshots share one Stokes I
    # range (from SNAPSHOT_FLUX_FLOOR_MJY), one V/I range and one chi range
    snaps = [f for f in fitted if f[0]['snapshot'] >= 0]
    if snaps:
        flux_shared = (SNAPSHOT_FLUX_FLOOR_MJY, max(flux_top(f[0], f[3]) for f in snaps) * FLUX_TOP_PAD)
        ranges = np.array([cp_range(f[5], f[4]) for f in snaps])
        cp_shared = (ranges[:, 0].min(), ranges[:, 1].max())
        chi_shared = max(chi_limit(f[0], f[3]) for f in snaps)
    for item, draws, plain, summary, cp, cp_all in fitted:
        if item['snapshot'] >= 0:
            limits = (flux_shared, cp_shared, chi_shared)
        else:
            limits = (flux_range(item, summary), cp_range(cp_all, cp), chi_limit(item, summary))
        plot_spectrum(item, draws, plain, summary, cp, cp_all, grid, xlim, *limits, rng)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_TABLE, index=False, float_format='%.6g')
    print(f'Saved {RESULTS_TABLE}')
    if SNAPSHOT_EPOCH is not None:
        plot_evolution(table[table['snapshot'] >= 0],
                       read(f'{DATA_DIR}/snapshots/snapshots_{SNAPSHOT_EPOCH}.csv'))


if __name__ == '__main__':
    main()
