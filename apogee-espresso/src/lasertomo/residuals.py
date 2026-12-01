"""Two-frame (barycentric + topocentric) differential residual builder & LSF matched filter."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

C_KMS = 299792.458

# Strong Earth-atmosphere O2 telluric bands (vacuum Angstroms in topocentric/Earth frame)
# where atmospheric transmission collapses and variable residuals dominate noise.
TELLURIC_O2_BANDS_A: tuple[tuple[float, float], ...] = (
    (6275.0, 6322.0),  # O2 gamma-band
    (6864.0, 6945.0),  # O2 B-band
    (7590.0, 7690.0),  # O2 A-band
)


@dataclass
class ResidualCube:
    """Prepared differential residual cube and precomputed LSF matched-filter products."""

    wave: np.ndarray           # (N_pix,) float64 vacuum barycentric Angstroms
    dv_kms: float              # pixel spacing in km/s (0.5000 for ESPRESSO S1D)
    sigma_lsf_px: float        # Gaussian LSF sigma in pixels
    master_flux: np.ndarray    # (N_pix,) float32 barycentric median stellar spectrum (erg/cm^2/s/A)
    master_err: np.ndarray     # (N_pix,) float32 empirical error on master spectrum
    resid: np.ndarray          # (N_ep, N_pix) float32 cleaned differential residual (erg/cm^2/s/A)
    inv_var: np.ndarray        # (N_ep, N_pix) float32 effective inverse variance (Huber-clamped)
    raw_inv_var: np.ndarray    # (N_ep, N_pix) float32 unclamped inverse variance (for transient search)
    scale: np.ndarray          # (N_ep, N_pix) float32 smooth throughput normalization factor
    mf_num: np.ndarray         # (N_ep, N_pix) float32 per-epoch LSF matched-filter numerator
    mf_den: np.ndarray         # (N_ep, N_pix) float32 per-epoch LSF matched-filter denominator
    berv_kms: np.ndarray       # (N_ep,) float64
    bjd: np.ndarray            # (N_ep,) float64


def shift_rows_linear(arr: np.ndarray, shifts_px: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Shift each row i of 2D array `arr` by `shifts_px[i]` (positive shifts move data right).

    Output at pixel p samples input at pixel (p - shift).
    """
    n_ep, n_pix = arr.shape
    out = np.full_like(arr, fill, dtype=np.float32)
    x = np.arange(n_pix, dtype=np.float64)
    for i in range(n_ep):
        s = float(shifts_px[i])
        src = x - s
        i0 = np.floor(src).astype(np.int64)
        frac = (src - i0).astype(np.float32)
        valid = (i0 >= 0) & (i0 < n_pix - 1)
        idx = i0[valid]
        v0 = arr[i, idx]
        v1 = arr[i, idx + 1]
        out[i, valid] = v0 * (1.0 - frac[valid]) + v1 * frac[valid]
    return out


def lsf_kernel(sigma_px: float, half_width: int | None = None) -> tuple[np.ndarray, float]:
    """Return unit-peak Gaussian LSF kernel g(dp) and its integral in pixels."""
    if half_width is None:
        half_width = max(5, int(np.ceil(4.0 * sigma_px)))
    dp = np.arange(-half_width, half_width + 1, dtype=np.float64)
    g = np.exp(-0.5 * (dp / sigma_px) ** 2)
    return g.astype(np.float32), float(g.sum())


def _telluric_o2_mask(wave: np.ndarray, berv_kms: np.ndarray) -> np.ndarray:
    """Return boolean mask (N_ep, N_pix) = True where pixel is inside a deep Earth O2 band."""
    n_ep = len(berv_kms)
    n_pix = len(wave)
    mask = np.zeros((n_ep, n_pix), dtype=np.bool_)
    for i in range(n_ep):
        # Convert barycentric wave back to topocentric (Earth) wavelength
        dop = 1.0 + float(berv_kms[i]) / C_KMS
        w_topo = wave / dop
        for lo, hi in TELLURIC_O2_BANDS_A:
            mask[i] |= (w_topo >= lo) & (w_topo <= hi)
    return mask


def build_residuals(
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    good: np.ndarray,
    bjd: np.ndarray,
    berv_kms: np.ndarray,
    dv_kms: float = 0.5,
    spec_res: float = 140000.0,
    cont_window_px: int = 501,
    n_topo_pca: int = 3,
    n_bary_pca: int = 2,
    huber_z: float = 6.0,
    mask_telluric_o2: bool = True,
) -> ResidualCube:
    """Build cleaned two-frame differential residuals and LSF matched-filter arrays."""
    n_ep, n_pix = flux.shape
    f = flux.astype(np.float32, copy=True)
    e = err.astype(np.float32, copy=True)
    g = good.astype(np.bool_, copy=True)

    # Mask invalid/zero pixels and opaque Earth O2 telluric bands (in topocentric frame)
    g &= np.isfinite(f) & np.isfinite(e) & (e > 0)
    if mask_telluric_o2:
        g &= ~_telluric_o2_mask(wave, berv_kms)

    f_nan = np.where(g, f, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        # 1. Global epoch scaling first using clean red continuum (5500-7500 A)
        ref_band = (wave >= 5500.0) & (wave <= 7500.0)
        if not np.any(ref_band):
            ref_band = np.ones(n_pix, dtype=np.bool_)
        ep_med = np.nanmedian(f_nan[:, ref_band], axis=1)
        pos_ep = ep_med[np.isfinite(ep_med) & (ep_med > 0)]
        med_all = float(np.nanmedian(pos_ep)) if len(pos_ep) else 1.0
        coarse_scale = np.where(np.isfinite(ep_med) & (ep_med > 0), ep_med / med_all, 1.0).astype(np.float32)

        f_coarse = f_nan / coarse_scale[:, None]
        master0 = np.nanmedian(f_coarse, axis=0).astype(np.float32)

        # Smooth wavelength-dependent ratio per epoch (differential dispersion / blaze)
        scale = np.repeat(coarse_scale[:, None], n_pix, axis=1).astype(np.float32)
        fin_m0 = master0[np.isfinite(master0)]
        m0_floor = float(np.nanpercentile(fin_m0, 5)) if len(fin_m0) else 0.0
        pos_master = np.isfinite(master0) & (master0 > max(m0_floor, 0.0))
        for i in range(n_ep):
            ratio = np.full(n_pix, np.nan, dtype=np.float32)
            ok = g[i] & pos_master & (f_coarse[i] > 0)
            ratio[ok] = f_coarse[i, ok] / master0[ok]
            r_fill = np.where(np.isfinite(ratio), np.clip(ratio, 0.2, 5.0), 1.0)
            r_med = median_filter(r_fill, size=101, mode="nearest")
            r_smooth = uniform_filter1d(r_med, size=cont_window_px, mode="nearest")
            r_smooth = np.clip(r_smooth, 0.2, 5.0).astype(np.float32)
            scale[i] = coarse_scale[i] * r_smooth

        f_norm = np.where(g, f / scale, np.nan).astype(np.float32)
        e_norm = np.where(g, e / scale, np.nan).astype(np.float32)

        # 2. Barycentric-frame master spectrum subtraction
        master_flux = np.nanmedian(f_norm, axis=0).astype(np.float32)
        good_count = np.sum(g, axis=0)
        master_err = (
            np.nanmedian(e_norm, axis=0) / np.sqrt(np.maximum(good_count, 1))
        ).astype(np.float32)
        resid = (f_norm - master_flux[None, :]).astype(np.float32)

        # 3. Topocentric-frame (Earth-frame) cleaning (tellurics, airglow, FP bleed)
        berv_shifts_px = berv_kms / dv_kms
        if np.nanstd(berv_shifts_px) > 1.0 and n_ep >= 8:
            topo = shift_rows_linear(resid, -berv_shifts_px, fill=np.nan)
            topo_med = np.nanmedian(topo, axis=0).astype(np.float32)
            topo_med = np.where(np.isfinite(topo_med), topo_med, 0.0)
            topo_clean = topo - topo_med[None, :]

            if n_topo_pca > 0 and n_ep > n_topo_pca + 5:
                pix_mad = np.nanmedian(np.abs(topo_clean), axis=0) * 1.4826
                pix_mad = np.where(np.isfinite(pix_mad) & (pix_mad > 0), pix_mad, 1.0)
                z_topo = np.where(np.isfinite(topo_clean), np.clip(topo_clean / pix_mad[None, :], -8.0, 8.0), 0.0)
                gram = (z_topo @ z_topo.T).astype(np.float64)
                _, evecs = np.linalg.eigh(gram)
                u_top = evecs[:, -n_topo_pca:].astype(np.float32)
                tc_zero = np.where(np.isfinite(topo_clean), topo_clean, 0.0)
                proj = u_top @ (u_top.T @ tc_zero)
                topo_model = topo_med[None, :] + proj
            else:
                topo_model = np.broadcast_to(topo_med[None, :], topo.shape).copy()

            bary_topo_model = shift_rows_linear(topo_model, +berv_shifts_px, fill=0.0)
            resid = np.where(g, resid - bary_topo_model, np.nan).astype(np.float32)

        # 4. Second-pass barycentric median + low-rank barycentric PCA (stellar flares/activity at Kp=0)
        bary_med2 = np.nanmedian(resid, axis=0).astype(np.float32)
        bary_med2 = np.where(np.isfinite(bary_med2), bary_med2, 0.0)
        resid = np.where(g, resid - bary_med2[None, :], np.nan).astype(np.float32)

        if n_bary_pca > 0 and n_ep > n_bary_pca + 5:
            pix_mad = np.nanmedian(np.abs(resid), axis=0) * 1.4826
            pix_mad = np.where(np.isfinite(pix_mad) & (pix_mad > 0), pix_mad, 1.0)
            z_bary = np.where(np.isfinite(resid), np.clip(resid / pix_mad[None, :], -8.0, 8.0), 0.0)
            gram = (z_bary @ z_bary.T).astype(np.float64)
            _, evecs = np.linalg.eigh(gram)
            u_bary = evecs[:, -n_bary_pca:].astype(np.float32)
            r_zero = np.where(np.isfinite(resid), resid, 0.0)
            resid = np.where(g, resid - (u_bary @ (u_bary.T @ r_zero)), np.nan).astype(np.float32)

        # 5. Empirical per-pixel variance calibration (barycentric + topocentric scatter)
        emp_sig_bary = (1.4826 * np.nanmedian(np.abs(resid), axis=0)).astype(np.float32)
        emp_sig_bary = np.where(np.isfinite(emp_sig_bary) & (good_count >= 5), emp_sig_bary, np.inf)

        if np.nanstd(berv_shifts_px) > 1.0 and n_ep >= 8:
            resid_topo = shift_rows_linear(resid, -berv_shifts_px, fill=np.nan)
            emp_sig_topo = (1.4826 * np.nanmedian(np.abs(resid_topo), axis=0)).astype(np.float32)
            emp_sig_topo = np.where(np.isfinite(emp_sig_topo), emp_sig_topo, 0.0)
            emp_sig_topo_bary = shift_rows_linear(
                np.broadcast_to(emp_sig_topo[None, :], resid.shape).copy(),
                +berv_shifts_px,
                fill=np.inf,
            )
        else:
            emp_sig_topo_bary = np.zeros_like(resid, dtype=np.float32)

    eff_err = np.maximum(e_norm, np.maximum(emp_sig_bary[None, :], emp_sig_topo_bary))
    valid = (
        g
        & np.isfinite(resid)
        & np.isfinite(eff_err)
        & (eff_err > 0)
        & (good_count[None, :] >= max(5, n_ep // 4))
    )
    raw_inv_var = np.where(valid, 1.0 / (eff_err**2), 0.0).astype(np.float32)

    # 6. Per-epoch Huber clamping (protects coherent Kp-lambda0 stack from single-epoch cosmic rays)
    z_pix = np.where(valid, resid * np.sqrt(raw_inv_var), 0.0)
    if huber_z > 0:
        abs_z = np.abs(z_pix)
        huber_weight = np.where(abs_z > huber_z, huber_z / np.maximum(abs_z, 1e-12), 1.0).astype(np.float32)
        resid_clean = np.where(valid, resid, 0.0).astype(np.float32)
        w_eff = (raw_inv_var * huber_weight).astype(np.float32)
    else:
        resid_clean = np.where(valid, resid, 0.0).astype(np.float32)
        w_eff = raw_inv_var

    # 7. Precompute per-epoch LSF matched-filter numerator and denominator
    sigma_lsf_px = (C_KMS / spec_res) / (2.354820045 * dv_kms)
    kern, _ = lsf_kernel(sigma_lsf_px)
    kern2 = kern * kern

    mf_num = np.empty_like(resid_clean, dtype=np.float32)
    mf_den = np.empty_like(resid_clean, dtype=np.float32)
    wr = w_eff * resid_clean
    for i in range(n_ep):
        mf_num[i] = np.convolve(wr[i], kern, mode="same")
        mf_den[i] = np.convolve(w_eff[i], kern2, mode="same")

    pad = len(kern) // 2 + 2
    mf_num[:, :pad] = 0.0
    mf_num[:, -pad:] = 0.0
    mf_den[:, :pad] = 0.0
    mf_den[:, -pad:] = 0.0

    return ResidualCube(
        wave=wave,
        dv_kms=dv_kms,
        sigma_lsf_px=sigma_lsf_px,
        master_flux=master_flux,
        master_err=master_err,
        resid=resid_clean,
        inv_var=w_eff,
        raw_inv_var=raw_inv_var,
        scale=scale,
        mf_num=mf_num,
        mf_den=mf_den,
        berv_kms=np.asarray(berv_kms, dtype=np.float64),
        bjd=np.asarray(bjd, dtype=np.float64),
    )
