"""Complementary laser search modes:
  - Mode B: Static barycentric stacked master spectrum (Kp = 0)
  - Mode C: Intermittent / pulsed single-epoch LSF-matched transients
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from lasertomo.residuals import C_KMS, ResidualCube, lsf_kernel
from lasertomo.tomography import eirp_to_tx_power_w, line_flux_to_eirp_w

# Major known stellar chromospheric / flare emission lines (vacuum Angstroms)
# Used to FLAG (not silently delete) known astrophysical lines in static & transient modes.
KNOWN_STELLAR_LINES_VAC_A: list[tuple[str, float]] = [
    ("CaII_H", 3969.59),
    ("CaII_K", 3934.77),
    ("H_eps", 3971.20),
    ("H_delta", 4102.89),
    ("H_gamma", 4341.68),
    ("HeI_4471", 4472.73),
    ("H_beta", 4862.68),
    ("MgI_b1", 5185.05),
    ("MgI_b2", 5174.12),
    ("MgI_b4", 5168.76),
    ("HeI_D3", 5877.25),
    ("NaI_D2", 5891.58),
    ("NaI_D1", 5897.56),
    ("H_alpha", 6564.61),
    ("HeI_6678", 6679.99),
    ("LiI_6708", 6709.61),
    ("HeI_7065", 7067.14),
    ("KI_7665", 7667.01),
    ("KI_7699", 7701.08),
]

# Major terrestrial night-sky airglow emission lines (vacuum Angstroms, Earth frame)
KNOWN_AIRGLOW_VAC_A: list[tuple[str, float]] = [
    ("OI_5577", 5578.89),
    ("NaI_D2_sky", 5891.58),
    ("NaI_D1_sky", 5897.56),
    ("OI_6300", 6302.05),
    ("OI_6364", 6365.54),
]


def match_known_line(wave_rest_A: float, tol_kms: float = 40.0) -> str:
    """Return known stellar line name if within tol_kms of vacuum rest wavelength."""
    for name, w0 in KNOWN_STELLAR_LINES_VAC_A:
        if abs(wave_rest_A - w0) / w0 * C_KMS <= tol_kms:
            return name
    return ""


def match_airglow(wave_topo_A: float, tol_kms: float = 25.0) -> str:
    """Return known Earth airglow line name if within tol_kms in topocentric frame."""
    for name, w0 in KNOWN_AIRGLOW_VAC_A:
        if abs(wave_topo_A - w0) / w0 * C_KMS <= tol_kms:
            return name
    return ""


def _fit_lsf_1d(seg: np.ndarray, seg_err: np.ndarray, sigma_lsf_px: float, dv_kms: float) -> tuple[float, float, float]:
    """Fit a free-width Gaussian around the center of a 1D residual cutout."""
    half = len(seg) // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    scale = float(np.max(np.abs(seg[max(0, half - 4) : min(len(seg), half + 5)])))
    if not np.isfinite(scale) or scale <= 0:
        return np.nan, np.nan, np.nan
    y = seg / scale
    e = seg_err / scale
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() < 8:
        return np.nan, np.nan, np.nan
    try:
        p0 = [max(0.1, float(y[half])), 0.0, sigma_lsf_px, 0.0]
        bounds = ([0.0, -2.5, 0.25, -5.0], [5.0, 2.5, 12.0, 5.0])
        popt, _ = curve_fit(
            lambda xx, a, x0, s, c: a * np.exp(-0.5 * ((xx - x0) / s) ** 2) + c,
            x[ok],
            y[ok],
            p0=p0,
            sigma=e[ok],
            absolute_sigma=True,
            bounds=bounds,
            maxfev=2500,
        )
        sig = float(popt[2])
        fwhm_kms = sig * 2.354820045 * dv_kms
        mod = popt[0] * np.exp(-0.5 * ((x - popt[1]) / popt[2]) ** 2) + popt[3]
        rchi2 = float(np.sum(((y[ok] - mod[ok]) / e[ok]) ** 2) / max(1, ok.sum() - 4))
        return sig, fwhm_kms, rchi2
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, np.nan


def search_static_master(
    cube: ResidualCube,
    dist_pc: float,
    sys_rv_kms: float = 0.0,
    z_thresh: float = 10.0,
    max_candidates: int = 30,
) -> pd.DataFrame:
    """Mode B: Search the ultra-high-SNR stacked master spectrum for static unresolved laser spikes.

    Uses a tight running-median baseline (width ~ 35 px = 17.5 km/s >> 4.3 px LSF) to subtract
    broad stellar continuum & absorption bands, then applies an LSF matched filter and rejects
    broad chromospheric emission lines by FWHM fit.
    """
    m = cube.master_flux.astype(np.float64)
    me = cube.master_err.astype(np.float64)
    ok = np.isfinite(m) & np.isfinite(me) & (me > 0)
    if ok.sum() < 1000:
        return pd.DataFrame()

    m_fill = np.where(ok, m, 0.0)
    # Local continuum/pseudo-continuum baseline (~35 px = 17.5 km/s)
    baseline = median_filter(m_fill, size=35, mode="nearest")
    excess = np.where(ok, m - baseline, 0.0)

    # Local empirical scatter of excess (accounts for dense stellar absorption forest!)
    # Use rolling MAD approximation over 201 px
    abs_ex = np.abs(excess)
    loc_mad = 1.4826 * median_filter(abs_ex, size=201, mode="nearest")
    eff_e = np.maximum(me, loc_mad)
    w = np.where(ok & (eff_e > 0), 1.0 / (eff_e**2), 0.0)

    kern, kern_sum = lsf_kernel(cube.sigma_lsf_px)
    kern2 = kern * kern
    num = np.convolve(w * excess, kern, mode="same")
    den = np.convolve(w, kern2, mode="same")
    z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)

    # Mask edges
    pad = 40
    z[:pad] = 0.0
    z[-pad:] = 0.0

    # Local maxima above z_thresh
    hits = np.flatnonzero(z >= z_thresh)
    peaks: list[tuple[float, int]] = []
    n_pix = len(z)
    for p in hits:
        val = float(z[p])
        if val >= z[p - 1] and val >= z[p + 1]:
            peaks.append((val, int(p)))
    peaks.sort(reverse=True)

    kept: list[tuple[float, int]] = []
    for val, p in peaks:
        if all(abs(p - pk) > 25 for _, pk in kept):
            kept.append((val, p))
            if len(kept) >= max_candidates:
                break

    rows: list[dict] = []
    half = 15
    for z_val, p0 in kept:
        seg = excess[p0 - half : p0 + half + 1]
        seg_e = eff_e[p0 - half : p0 + half + 1]
        sig_px, fwhm_kms, rchi2 = _fit_lsf_1d(seg, seg_e, cube.sigma_lsf_px, cube.dv_kms)

        w_bary = float(cube.wave[p0])
        w_rest = w_bary / (1.0 + sys_rv_kms / C_KMS)
        dlambda_px = w_bary * (cube.dv_kms / C_KMS)
        peak_flam = float(num[p0] / den[p0]) if den[p0] > 0 else 0.0
        line_flux = peak_flam * dlambda_px * kern_sum
        eirp_w = float(line_flux_to_eirp_w(line_flux, dist_pc))
        tx10m_w = float(eirp_to_tx_power_w(eirp_w, w_bary, dish_m=10.0))

        known_line = match_known_line(w_rest)
        lsf_ok = bool(np.isfinite(sig_px) and (0.55 * cube.sigma_lsf_px <= sig_px <= 1.8 * cube.sigma_lsf_px))
        # Must be genuinely above neighboring stellar continuum (not a narrow gap between two deep absorption lines)
        # Check that peak is strictly above 90th percentile of surrounding 100 px master flux
        win = m[max(0, p0 - 60) : min(n_pix, p0 + 61)]
        win_ok = win[np.isfinite(win)]
        above_cont = bool(len(win_ok) > 10 and m[p0] > np.percentile(win_ok, 92) + 3.0 * eff_e[p0])

        rows.append(
            {
                "p0": p0,
                "wave_bary_A": w_bary,
                "wave_star_rest_A": w_rest,
                "z_static": z_val,
                "fit_sigma_px": sig_px,
                "fit_fwhm_kms": fwhm_kms,
                "fit_rchi2": rchi2,
                "eirp_w": eirp_w,
                "tx10m_w": tx10m_w,
                "known_line": known_line,
                "above_cont": above_cont,
                "lsf_ok": lsf_ok,
                "vet_pass": bool(lsf_ok and above_cont and (known_line == "")),
            }
        )

    return pd.DataFrame(rows)


def search_intermittent_transients(
    cube: ResidualCube,
    dist_pc: float,
    sys_rv_kms: float = 0.0,
    z_thresh: float = 12.0,
    max_candidates: int = 30,
) -> pd.DataFrame:
    """Mode C: Search individual epochs for bright intermittent/pulsed LSF-shaped lasers.

    Uses UNCLAMPED `raw_inv_var` so bright single-epoch lasers are not attenuated by Huber clamping,
    then strictly vets LSF Gaussian width (rejecting 1-2 px cosmic rays and broad stellar flares)
    and checks against known stellar flare lines and Earth-frame airglow lines.
    """
    n_ep, n_pix = cube.resid.shape
    kern, kern_sum = lsf_kernel(cube.sigma_lsf_px)
    kern2 = kern * kern
    pad = 20

    raw_hits: list[tuple[float, int, int, float]] = []  # (z, ep_idx, p0, peak_flam)
    for i in range(n_ep):
        w = cube.raw_inv_var[i]
        r = cube.resid[i]
        num = np.convolve(w * r, kern, mode="same")
        den = np.convolve(w, kern2, mode="same")
        z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
        z[:pad] = 0.0
        z[-pad:] = 0.0
        idx = np.flatnonzero(z >= z_thresh)
        for p in idx:
            val = float(z[p])
            if val >= z[p - 1] and val >= z[p + 1]:
                raw_hits.append((val, i, int(p), float(num[p] / den[p])))

    raw_hits.sort(reverse=True)
    kept: list[tuple[float, int, int, float]] = []
    for item in raw_hits:
        _, ep_i, p0, _ = item
        if all((ep_i != k[1]) or (abs(p0 - k[2]) > 25) for k in kept):
            kept.append(item)
            if len(kept) >= max_candidates * 2:
                break

    rows: list[dict] = []
    half = 15
    for z_val, ep_i, p0, peak_flam in kept:
        seg = cube.resid[ep_i, p0 - half : p0 + half + 1].astype(np.float64)
        w_seg = cube.raw_inv_var[ep_i, p0 - half : p0 + half + 1].astype(np.float64)
        seg_e = np.where(w_seg > 0, 1.0 / np.sqrt(np.maximum(w_seg, 1e-30)), np.inf)
        sig_px, fwhm_kms, rchi2 = _fit_lsf_1d(seg, seg_e, cube.sigma_lsf_px, cube.dv_kms)

        # Reject 1-pixel spikes via sharpness ratio: for Gaussian sigma=1.82 px,
        # ratio of neighbors (p0-1, p0+1) to peak (p0) is exp(-0.5/1.82^2) ~ 0.86!
        # A 1-pixel cosmic ray has neighbor/peak < 0.25!
        c_val = float(seg[half])
        nb_mean = 0.5 * (float(seg[half - 1]) + float(seg[half + 1]))
        nb_ratio = (nb_mean / c_val) if c_val > 0 else 0.0

        w_bary = float(cube.wave[p0])
        w_rest = w_bary / (1.0 + sys_rv_kms / C_KMS)
        w_topo = w_bary / (1.0 + float(cube.berv_kms[ep_i]) / C_KMS)
        known_line = match_known_line(w_rest)
        airglow = match_airglow(w_topo)

        dlambda_px = w_bary * (cube.dv_kms / C_KMS)
        line_flux = peak_flam * dlambda_px * kern_sum
        eirp_w = float(line_flux_to_eirp_w(line_flux, dist_pc))
        tx10m_w = float(eirp_to_tx_power_w(eirp_w, w_bary, dish_m=10.0))

        lsf_ok = bool(
            np.isfinite(sig_px)
            and (0.6 * cube.sigma_lsf_px <= sig_px <= 1.8 * cube.sigma_lsf_px)
            and (nb_ratio >= 0.45)
            and (np.isfinite(rchi2) and rchi2 < 5.0)
        )
        vet_pass = bool(lsf_ok and (known_line == "") and (airglow == ""))

        rows.append(
            {
                "epoch_idx": ep_i,
                "bjd": float(cube.bjd[ep_i]),
                "berv_kms": float(cube.berv_kms[ep_i]),
                "p0": p0,
                "wave_bary_A": w_bary,
                "wave_star_rest_A": w_rest,
                "wave_topo_A": w_topo,
                "z_transient": z_val,
                "nb_ratio": nb_ratio,
                "fit_sigma_px": sig_px,
                "fit_fwhm_kms": fwhm_kms,
                "fit_rchi2": rchi2,
                "eirp_w": eirp_w,
                "tx10m_w": tx10m_w,
                "known_line": known_line,
                "airglow": airglow,
                "lsf_ok": lsf_ok,
                "vet_pass": vet_pass,
            }
        )
        if len(rows) >= max_candidates:
            break

    return pd.DataFrame(rows)
