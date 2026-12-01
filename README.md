# archival-seti

Multi-wavelength archival technosignature searches, self-supervised stellar anomaly detection, and raw-frame detector forensics across **230,000+ stars** in public astronomical archives (**SDSS APOGEE DR17**, **ESO ESPRESSO & HARPS**, **GALAH DR4**, **Gaia DR3 × 2MASS × AllWISE**, and **TESS SPOC**).

Every survey in this repository follows three strict rules:
1. **End-to-end injection-recovery calibration** into raw fluxes or light curves to convert null results into quantitative physical upper limits.
2. **Native detector-frame forensics** (`apVisit`, 500 s `ap1D`, `fiber ± 1`, 2D TESS `TPF`, 92-MP 2D VLT `CCD290red`, CatWISE2020 PM) to close 100% of unflagged (`PIXMASK = 0`) pipeline artifacts.
3. **Built-in astrophysical controls** blindly recovered by the exact search pipelines (`H I Br 15` emission, solar-twin rocky planet engulfment, Dwarf Barium AGB binaries, `KELT-9 b` gravity darkening, Solar-System asteroids, `TW Hya`, `V4046 Sgr`, `MP Mus`, and Project Hephaistos II).

---

## Survey Summary

| Directory | Archive & Band | Sample Analyzed | Calibrated Upper Limit | Key Controls & Forensics |
| :--- | :--- | :---: | :---: | :--- |
| [`apogee-espresso/`](apogee-espresso/) | **SDSS APOGEE DR17** (`1.51–1.70 µm`, $R \approx 22{,}500$) | **20,674** stars (**126,378** visits, incl. 851 exoplanet hosts & 821 Galactic Center Core) | **1.3–21 kW** (`6–11 pc`), **1.7–2.7 MW** (Kepler), **1–2 GW** (GC `8.2 kpc`) | Recovered `H I Br 15`; closed 100% of 145 hits (5 unflagged H2RG artifact modes incl. `apFlat` 2-col step & `Kepler-1498` persistence decay $\tau \approx 3.8\text{ min}$). Includes AASTeX manuscript in [`apogee-espresso/paper/`](apogee-espresso/paper/). |
| [`apogee-espresso/`](apogee-espresso/) | **ESO ESPRESSO & HARPS** (`0.38–0.79 µm`, $R \approx 140\text{k}$) | **14,817** spectra (**407** planet-runs across 173 hosts) | **0.12 W** (`10 m` Tx on Proxima Cen b) | 560-cell $360^\circ$ RV closure; closed top hit on raw 92-MP 2D VLT `CCD290red` twin-slicer frames. |
| [`galah-manifold/`](galah-manifold/) | **GALAH DR4 + Gaia DR3** (`0.47–0.79 µm`, 25 elements) | **749,505** matched (**1,885** 6D pairs, **169,111** quiet FGK dwarfs) | **$< 1.8 \times 10^{-5}$** (`95% CL`, down to `0.002–0.024 M_Moon`) | PyTorch `MaskedChemAE` + `ChemCVAE` (**5.2× PR-AUC** over 1D Z-scores, `0.9999 ROC-AUC` on odd-even Z); recovered solar-twin engulfment, 5 dBa AGB binaries, and **734** unflagged single-line glitches. |
| [`wise-100pc/`](wise-100pc/) | **Gaia DR3 × 2MASS × AllWISE** (`3.4–22 µm`) | **37,384** matched (**25,153** clean 100 pc FGK dwarfs) | **$< 1.2 \times 10^{-4}$** (`95% CL`, $\gamma \ge 1\%$ Dyson spheres) | PyTorch `HeteroscedasticSEDNet` (`0.0257 mag` W3 MAD, `100%` Recall@5σ); blindly recovered `TW Hya`, `V4046 Sgr`, `MP Mus`, & Project Hephaistos II; proved `~5×` Galactic-plane cirrus overdensity. |
| [`tess-spoc/`](tess-spoc/) | **TESS SPOC** (`0.60–1.00 µm`, 2-min & 20-sec) | **12,543** stars (**33,068** sector light curves) | **0** stationary FGK optical pulses | Recovered `KELT-9 b`, `TOI-3884 b`, and **12** Solar-System asteroids via 7-slice 2D `TPF` motion tracking. |

*(Companion Gaia DR4 gray-dimming & astrometry package: `achromatic` — ready for the Dec 2, 2026 Gaia DR4 release.)*

---

## Running Unit Tests

Each subproject includes synthetic injection-recovery and physics unit tests runnable with `pytest`:
```bash
PYTHONPATH=apogee-espresso/src pytest apogee-espresso/tests
PYTHONPATH=galah-manifold/src  pytest galah-manifold/tests
PYTHONPATH=wise-100pc/src      pytest wise-100pc/tests
PYTHONPATH=tess-spoc/src       pytest tess-spoc/tests
```

## Website & Contact
- Research portfolio: **[dpd.dev](https://dpd.dev)**
- Author: David Dimond
