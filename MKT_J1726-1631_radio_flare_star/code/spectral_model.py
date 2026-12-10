"""
The spectral models of fit_spectra.py and where it saves its results, shared with plot_snapshots.py (which then
needs no PyMC). Stokes I in mJy, frequency nu in GHz:
    'broken': S (nu / nu_br)^alpha1 below nu_br, S (nu / nu_br)^alpha2 above   (S = flux density at the break)
    'single': S (nu / NU_REF_GHZ)^alpha
    plus S_floor ('floor'), a flat component, where fitted.
"""

import numpy as np

NU_REF_GHZ = 1.284                            # 'single' model reference frequency
FIT_DIR = '../results/fits'                   # Posterior draws of every fit (.npz)
RESULTS_TABLE = '../results/spectral_fits.csv'   # One row per spectrum: its preferred fit


def model_flux(model, freq, p):
    """Model Stokes I (mJy) at freq (GHz) for parameters p (scalars, or arrays broadcasting against freq)."""
    if model == 'broken':
        ratio = freq / p['nu_br']
        flux = p['S'] * np.where(freq <= p['nu_br'], ratio ** p['alpha1'], ratio ** p['alpha2'])
    else:
        flux = p['S'] * (freq / NU_REF_GHZ) ** p['alpha']
    return flux + p.get('floor', 0.0)
