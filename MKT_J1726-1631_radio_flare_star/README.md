# MKT J1726−1631: a flaring radio star found with MeerKAT

Data products and figure-reproduction code for the discovery paper on **MKT J1726−1631**. This highly circularly polarised, flaring radio star was found in MeerKAT monitoring of the field of the X-ray binary Swift J1727.8−1613.

The data are plain-text MeerKAT measurements of the star, covering September 2023 to January 2026:

- a long-term light curve of 109 L-band (1.28 GHz) and 9 S-band (2.6–3.1 GHz) epochs, with Stokes I, Stokes V and V/I;
- snapshot (within-observation) light curves of three epochs: A (8 s snapshots), which catches a bright flare peaking near 28 mJy with V/I around +90%, and the fainter B and C (64 s snapshots), with C showing the opposite sign of circular polarisation;
- in-band L-band spectra (Stokes I and V per channel) for each of those epochs and for every snapshot within them.

The short Python scripts reproduce the paper's main light-curve and spectral-fit figures from these tables alone.

## Citation

If you use these data or code, please cite the paper:

> *(in prep.)*

## observations/

Every table is a comma-separated file. It opens with `#` lines that describe the data and each column, then one header row. Undefined values are `nan`. Read a table with, for example:

```python
import pandas as pd
data = pd.read_csv('observations/mfs_epochs.csv', comment='#')
```

| File | Contents |
|---|---|
| `mfs_epochs.csv` | The long-term light curve: one row per L-band and S-band epoch, from the image of each full observation (MFS). It gives the central time, frequency, restoring beam and frame-tied position with its errors. It also gives Stokes I and V, V/I, and `I_detected` (1 if detected, 0 if not). |
| `snapshots/full_observations.csv` | The full-observation values for the three snapshot epochs: A (`1698492680`, 2023-10-28), B (`1734161776`, 2024-12-14) and C (`1738383070`, 2025-02-01) |
| `snapshots/snapshots_<A,B,C>.csv` | One row per snapshot (time step) of each of those epochs: Stokes I and V, V/I, and `I_detected` |
| `snapshots/field_*.csv` | The same two kinds of table for a constant field source near the target, to check that the flux scale is stable |
| `spectra/spectrum_<A,B,C>_full.csv` | The in-band L-band spectrum of each full observation: Stokes I and V per channel |
| `spectra/spectra_<A,B,C>_snapshots.csv` | The spectrum of every snapshot, with one row per channel. Rows are keyed by `snapshot`, the same index as in the `snapshots` tables. |

Conventions:
- **Units:** flux densities are in mJy and V/I is in percent.
- **Rounding:** errors are given to two significant figures, and each value to the same decimal place.
- **Detections:** Stokes I counts as detected when I / error ≥ 3. V/I is given only where Stokes I is detected. Its error combines the V and I errors.
- **Positions:** the per-epoch errors in `mfs_epochs.csv` are relative to the other epochs. For an absolute position, add the frame-tie error and the frame systematic, both listed in the file's notes, in quadrature.
- **Clipped channels:** channels flagged `clipped` in the spectra have outlying errors and were left out of the paper's fits.

## fit_pngs.tar

Diagnostic plots of the image fits behind `mfs_epochs.csv`: one PNG per epoch (118 in all, L- and S-band). Extract them with `tar -xf fit_pngs.tar`, which gives a `fit_pngs/` directory. Each file is named `img_MJD<mjd>.png` by the epoch's central MJD, and its title gives the MeerKAT block ID, which matches `epoch_code` in `mfs_epochs.csv`.

Each plot is a 2×2 cutout around the target:
- **Top:** the Stokes I and V images with the fitted beam-shaped Gaussian (contours at 25, 50 and 75% of the peak) and the fitted flux densities. Also marked are the fit position, the peak pixel and the initial guess region.
- **Bottom:** the I and V residuals after subtracting the fit.

Use them to check any epoch's measurement by eye, for example a marginal detection or a non-detection limit.

## code/

Run each script from inside `code/`. Figures are written to `plots/` as `.pdf` and `.png`, and fit results to `results/`. The scripts read only the tables in `observations/`, and import only each other and standard packages: numpy, pandas, matplotlib, scipy, and pymc with nutpie for the fits.

```bash
cd code
python3 plot_light_curve.py
python3 fit_spectra.py
python3 plot_snapshots.py      # after fit_spectra.py, to overlay the fits
```

| Script | Makes |
|---|---|
| `plot_light_curve.py` | `light_curve`: the paper's long-term light curve. Stokes I and V/I against MJD, with limits for non-detections, the snapshot epochs A, B, C ringed, and the broad-band L+S pairs D, E circled. |
| `fit_spectra.py` | Bayesian power-law fits (see below). Writes `results/spectral_fits.csv`, the posterior draws in `results/fits/`, one plot per spectrum in `plots/spectra/`, and `plots/spectra/evolution_A`, the snapshot fits against time. |
| `plot_snapshots.py` | `snapshot_light_curves`: the paper's snapshot figure. Stokes I and V/I of every snapshot of A, B and C, with the field source inset, and each epoch's full-observation spectrum underneath. Run `fit_spectra.py` first to overlay the spectral fits and mark the example snapshots I–III. |
| `style.py`, `spectral_model.py` | The shared plotting style, and the spectral models with their output paths. |

`fit_spectra.py` fits each full-observation spectrum, A with a broken power law and B and C with single power laws. It then fits every snapshot of epoch A brighter than 3 mJy, within the continuous bright run, with a broken power law. Each broken power law is fitted with and without a flat floor, and the floor is kept only if a likelihood-ratio test prefers it at 3σ. Fits are saved and reused, so delete `results/fits/` after changing a setting. Sampling uses nutpie, as in the paper. If it isn't installed, set `SAMPLER = 'pymc'`, which is slower. Results can differ slightly from the paper because the sampler is random.

## A note on pipeline versions

Some of the more detailed analyses, such as the snapshot light curves and spectra, were run with a slightly different version of the pipeline than the long-term light curve. That's just the reality of radio data reduction: small tweaks to things like flagging and the choice of reference antenna nudge the measured values around a little. The effect is mostly a small shift of the whole flux scale, moving an entire spectrum up or down. The spectral shapes are much more robust. So, for example, the snapshot epochs' values in `mfs_epochs.csv` and in `snapshots/full_observations.csv` won't match exactly.
