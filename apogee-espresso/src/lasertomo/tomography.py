"""Vectorized Kp-lambda0 orbital Doppler tomography, automated vetting, and wattage calibration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from lasertomo.residuals import C_KMS, ResidualCube, lsf_kernel

PC_TO_CM = 3.0856775814913673e18
ERG_S_TO_W = 1.0e-7


@dataclass
class ScanResult:
    """Output of a Kp-lambda0 tomographic laser scan."""

    kp_grid: np.ndarray        # (N_kp,) km/s
    max_z_per_kp: np.ndarray   # (N_kp,) max calibrated Z at each Kp
    emp_mad_per_kp: np.ndarray # (N_kp,) empirical MAD of raw Z before calibration
    candidates: pd.DataFrame   # deduplicated peaks above threshold with full vetting metrics
    # Also store per-wavelength max Z across Kp > kp_min (compact 1D summary)
    best_z_wave: np.ndarray    # (N_pix,) float32
    best_kp_wave: np.ndarray   # (N_pix,) float32


def line_flux_to_eirp_w(line_flux_cgs: np.ndarray | float, dist_pc: float) -> np.ndarray | float:
    """Convert integrated line flux (erg cm^-2 s^-1) to isotropic power EIRP (Watts)."""
    d_cm = dist_pc * PC_TO_CM
    return 4.0 * np.pi * (d_cm**2) * line_flux_cgs * ERG_S_TO_W


def eirp_to_tx_power_w(
    eirp_w: np.ndarray | float,
    wave_angstrom: np.ndarray | float,
    dish_m: float = 10.0,
) -> np.ndarray | float:
    """Convert EIRP (Watts) to required laser power (Watts) for a diffraction-limited beam director."""
    lam_m = np.asarray(wave_angstrom, dtype=np.float64) * 1e-10
    gain = (np.pi * dish_m / lam_m) ** 2
    return eirp_w / gain


def _chunked_mad_normalize(z_raw: np.ndarray, chunk_px: int = 20000) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize 1D raw Z-score spectrum by local robust median & MAD.

    Returns (z_cal, local_mad_per_pixel, global_median_mad).
    """
    n = len(z_raw)
    z_cal = np.zeros(n, dtype=np.float32)
    local_mad = np.ones(n, dtype=np.float32)
    mads = []
    for start in range(0, n, chunk_px):
        end = min(n, start + chunk_px)
        seg = z_raw[start:end]
        nz = seg[seg != 0.0]
        if len(nz) < 100:
            continue
        med = float(np.median(nz))
        mad = float(1.4826 * np.median(np.abs(nz - med)))
        if mad > 1e-6:
            z_cal[start:end] = np.where(seg != 0.0, (seg - med) / mad, 0.0)
            local_mad[start:end] = mad
            mads.append(mad)
    global_mad = float(np.median(mads)) if mads else 1.0
    return z_cal, local_mad, global_mad


def _stack_one_kp(
    mf_num: np.ndarray,
    mf_den: np.ndarray,
    shifts_px: np.ndarray,
    valid_lo: int,
    valid_hi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coherently stack matched-filter numerator & denominator along integer+fractional shifts.

    For a planet at velocity +v_p(t), a line emitted at rest pixel p0 appears at pixel:
        p_obs = p0 + v_p(t) / dv_kms = p0 + shifts_px[i]
    So to evaluate the stack at p0, we gather each epoch i at index (p0 + shifts_px[i]).
    """
    n_ep, n_pix = mf_num.shape
    num_sum = np.zeros(n_pix, dtype=np.float64)
    den_sum = np.zeros(n_pix, dtype=np.float64)

    for i in range(n_ep):
        s = float(shifts_px[i])
        i0 = int(np.floor(s))
        frac = s - i0
        w0 = 1.0 - frac
        w1 = frac
        # Output p0 in [valid_lo, valid_hi) samples src = p0 + i0 and p0 + i0 + 1
        src0 = valid_lo + i0
        src1 = valid_hi + i0
        num_sum[valid_lo:valid_hi] += w0 * mf_num[i, src0:src1] + w1 * mf_num[i, src0 + 1 : src1 + 1]
        den_sum[valid_lo:valid_hi] += w0 * mf_den[i, src0:src1] + w1 * mf_den[i, src0 + 1 : src1 + 1]

    z_raw = np.zeros(n_pix, dtype=np.float32)
    ok = den_sum > 0
    z_raw[ok] = (num_sum[ok] / np.sqrt(den_sum[ok])).astype(np.float32)
    return z_raw, num_sum, den_sum


def vet_candidate(
    cube: ResidualCube,
    u_orb: np.ndarray,
    p0: int,
    kp_kms: float,
    z_cal: float,
    dist_pc: float,
    sys_rv_kms: float = 0.0,
    emp_mad: float = 1.0,
    raw_catg: np.ndarray | None = None,
) -> dict:
    """Run deep automated false-positive vetoes on a single (p0, Kp) candidate."""
    n_ep, n_pix = cube.mf_num.shape
    shifts = (kp_kms * u_orb) / cube.dv_kms

    # 1. Per-epoch matched-filter contributions at (p0, kp)
    ep_num = np.zeros(n_ep, dtype=np.float64)
    ep_den = np.zeros(n_ep, dtype=np.float64)
    for i in range(n_ep):
        pos = p0 + float(shifts[i])
        i0 = int(np.floor(pos))
        if 0 <= i0 < n_pix - 1:
            f = pos - i0
            ep_num[i] = (1.0 - f) * cube.mf_num[i, i0] + f * cube.mf_num[i, i0 + 1]
            ep_den[i] = (1.0 - f) * cube.mf_den[i, i0] + f * cube.mf_den[i, i0 + 1]

    tot_num = float(ep_num.sum())
    tot_den = float(ep_den.sum())
    z_raw = tot_num / np.sqrt(tot_den) if tot_den > 0 else 0.0

    # Leave-1-out and leave-3-out stability (kills single-epoch cosmic rays / glitches!)
    # Rank epochs by positive contribution to numerator
    order_desc = np.argsort(ep_num)[::-1]
    z_loo1 = 0.0
    if n_ep > 2:
        rem1 = order_desc[1:]
        d1 = float(ep_den[rem1].sum())
        z_loo1 = (float(ep_num[rem1].sum()) / np.sqrt(d1) / emp_mad) if d1 > 0 else 0.0
    z_loo3 = 0.0
    if n_ep > 5:
        rem3 = order_desc[3:]
        d3 = float(ep_den[rem3].sum())
        z_loo3 = (float(ep_num[rem3].sum()) / np.sqrt(d3) / emp_mad) if d3 > 0 else 0.0

    max_ep_frac = float(ep_num[order_desc[0]] / tot_num) if tot_num > 0 else 1.0
    ep_z = np.where(ep_den > 0, ep_num / np.sqrt(np.maximum(ep_den, 1e-30)), 0.0)
    valid_ep = ep_den > 0
    n_valid_ep = int(valid_ep.sum())
    frac_pos_ep = float((ep_z[valid_ep] > 0).mean()) if n_valid_ep > 0 else 0.0

    # 2. Control-frame Z scores: Kp=0 (stellar rest frame) and -Kp (anti-phased orbit)
    def eval_at_kp(kp_test: float) -> float:
        sh = (kp_test * u_orb) / cube.dv_kms
        ns, ds = 0.0, 0.0
        for i in range(n_ep):
            pos = p0 + float(sh[i])
            i0 = int(np.floor(pos))
            if 0 <= i0 < n_pix - 1:
                f = pos - i0
                ns += (1.0 - f) * cube.mf_num[i, i0] + f * cube.mf_num[i, i0 + 1]
                ds += (1.0 - f) * cube.mf_den[i, i0] + f * cube.mf_den[i, i0 + 1]
        return (ns / np.sqrt(ds) / emp_mad) if ds > 0 else 0.0

    z_kp0 = eval_at_kp(0.0)
    z_neg_kp = eval_at_kp(-kp_kms)

    # 3. Stacked 1D profile around p0 (+-15 px) -> LSF width & goodness-of-fit + physical flux
    half = 15
    dp_grid = np.arange(-half, half + 1, dtype=np.float64)
    prof_num = np.zeros(len(dp_grid), dtype=np.float64)
    prof_den = np.zeros(len(dp_grid), dtype=np.float64)
    for i in range(n_ep):
        s = float(shifts[i])
        for j, dp in enumerate(dp_grid):
            pos = p0 + dp + s
            i0 = int(np.floor(pos))
            if 0 <= i0 < n_pix - 1:
                f = pos - i0
                w = (1.0 - f) * cube.inv_var[i, i0] + f * cube.inv_var[i, i0 + 1]
                r = (1.0 - f) * cube.resid[i, i0] + f * cube.resid[i, i0 + 1]
                prof_num[j] += w * r
                prof_den[j] += w

    prof = np.where(prof_den > 0, prof_num / np.maximum(prof_den, 1e-30), 0.0)
    prof_err = np.where(prof_den > 0, (1.0 / np.sqrt(np.maximum(prof_den, 1e-30))) * emp_mad, np.inf)

    # Fit free-width Gaussian: A * exp(-0.5*((x - x0)/sig)^2) + c
    # Normalize flux scale to O(1) so curve_fit Jacobian is well-conditioned for ~1e-15 cgs fluxes.
    fit_sigma_px = np.nan
    fit_fwhm_kms = np.nan
    fit_rchi2 = np.nan
    try:
        flux_scale = float(np.max(np.abs(prof[half - 4 : half + 5])))
        if flux_scale > 0 and np.isfinite(flux_scale):
            prof_s = prof / flux_scale
            err_s = prof_err / flux_scale
            ok_s = np.isfinite(err_s) & (err_s > 0)
            p_init = [max(0.1, float(np.max(prof_s[half - 3 : half + 4]))), 0.0, cube.sigma_lsf_px, 0.0]
            bounds = ([0.0, -3.0, 0.3, -5.0], [5.0, 3.0, 12.0, 5.0])
            popt, _ = curve_fit(
                lambda x, a, x0, sig, c: a * np.exp(-0.5 * ((x - x0) / sig) ** 2) + c,
                dp_grid[ok_s],
                prof_s[ok_s],
                p0=p_init,
                sigma=err_s[ok_s],
                absolute_sigma=True,
                bounds=bounds,
                maxfev=3000,
            )
            fit_sigma_px = float(popt[2])
            fit_fwhm_kms = float(fit_sigma_px * 2.354820045 * cube.dv_kms)
            model = popt[0] * np.exp(-0.5 * ((dp_grid - popt[1]) / popt[2]) ** 2) + popt[3]
            if ok_s.sum() > 5:
                fit_rchi2 = float(np.sum(((prof_s[ok_s] - model[ok_s]) / err_s[ok_s]) ** 2) / (ok_s.sum() - 4))
    except Exception:  # noqa: BLE001
        pass

    # Physical line flux (erg cm^-2 s^-1) from matched-filter peak amplitude A_hat = tot_num / tot_den
    wave_bary = float(cube.wave[p0])
    wave_star_rest = wave_bary / (1.0 + sys_rv_kms / C_KMS)
    dlambda_px = wave_bary * (cube.dv_kms / C_KMS)
    _, kern_sum = lsf_kernel(cube.sigma_lsf_px)
    peak_flam = tot_num / tot_den if tot_den > 0 else 0.0
    line_flux_cgs = peak_flam * dlambda_px * kern_sum
    eirp_w = float(line_flux_to_eirp_w(line_flux_cgs, dist_pc))
    tx10m_w = float(eirp_to_tx_power_w(eirp_w, wave_bary, dish_m=10.0))

    # 4. OBJ_SKY vs OBJ_FP consistency (if both exist)
    z_sky = np.nan
    z_fp = np.nan
    if raw_catg is not None:
        is_sky = np.array([str(c) == "OBJ_SKY" for c in raw_catg])
        is_fp = np.array([str(c) == "OBJ_FP" for c in raw_catg])
        if is_sky.sum() >= 3 and ep_den[is_sky].sum() > 0:
            z_sky = float(ep_num[is_sky].sum() / np.sqrt(ep_den[is_sky].sum()) / emp_mad)
        if is_fp.sum() >= 3 and ep_den[is_fp].sum() > 0:
            z_fp = float(ep_num[is_fp].sum() / np.sqrt(ep_den[is_fp].sum()) / emp_mad)

    # Automated pass/fail flags
    lsf_ok = bool(np.isfinite(fit_sigma_px) and (0.55 * cube.sigma_lsf_px <= fit_sigma_px <= 2.2 * cube.sigma_lsf_px))
    multi_epoch_ok = bool((z_loo1 >= 4.5) and (max_ep_frac < 0.35) and (frac_pos_ep >= 0.58))
    orbit_ok = bool((z_cal - z_kp0 >= 2.0) and (z_cal - z_neg_kp >= 2.0))
    vet_pass = bool(lsf_ok and multi_epoch_ok and orbit_ok)

    return {
        "p0": int(p0),
        "wave_bary_A": wave_bary,
        "wave_star_rest_A": wave_star_rest,
        "kp_kms": float(kp_kms),
        "z_cal": float(z_cal),
        "z_raw": float(z_raw),
        "z_loo1": float(z_loo1),
        "z_loo3": float(z_loo3),
        "max_ep_frac": max_ep_frac,
        "frac_pos_ep": frac_pos_ep,
        "n_valid_ep": n_valid_ep,
        "z_kp0": float(z_kp0),
        "z_neg_kp": float(z_neg_kp),
        "fit_sigma_px": fit_sigma_px,
        "fit_fwhm_kms": fit_fwhm_kms,
        "fit_rchi2": fit_rchi2,
        "line_flux_cgs": float(line_flux_cgs),
        "eirp_w": eirp_w,
        "tx10m_w": tx10m_w,
        "z_sky": z_sky,
        "z_fp": z_fp,
        "lsf_ok": lsf_ok,
        "multi_epoch_ok": multi_epoch_ok,
        "orbit_ok": orbit_ok,
        "vet_pass": vet_pass,
    }


def scan_kp_lambda(
    cube: ResidualCube,
    u_orb: np.ndarray,
    kp_grid: np.ndarray,
    dist_pc: float,
    sys_rv_kms: float = 0.0,
    z_thresh: float = 5.5,
    kp_min_orbit: float = 4.0,
    dedup_px: int = 25,
    max_candidates: int = 100,
    raw_catg: np.ndarray | None = None,
) -> ScanResult:
    """Run full vectorized Kp-lambda0 tomographic scan and vet top peaks."""
    n_ep, n_pix = cube.mf_num.shape
    max_shift = int(np.ceil(np.max(np.abs(kp_grid)) * np.max(np.abs(u_orb)) / cube.dv_kms)) + 3
    valid_lo = max_shift
    valid_hi = n_pix - max_shift

    n_kp = len(kp_grid)
    max_z_per_kp = np.zeros(n_kp, dtype=np.float64)
    emp_mad_per_kp = np.ones(n_kp, dtype=np.float64)
    best_z_wave = np.full(n_pix, -np.inf, dtype=np.float32)
    best_kp_wave = np.zeros(n_pix, dtype=np.float32)

    raw_peaks: list[tuple[float, int, float, float]] = []  # (z_cal, p0, kp, emp_mad)

    for k_idx, kp in enumerate(kp_grid):
        shifts = (float(kp) * u_orb) / cube.dv_kms
        z_raw, _, _ = _stack_one_kp(cube.mf_num, cube.mf_den, shifts, valid_lo, valid_hi)
        z_cal, local_mad, emp_mad = _chunked_mad_normalize(z_raw)
        emp_mad_per_kp[k_idx] = emp_mad
        max_z_per_kp[k_idx] = float(np.max(z_cal))

        if kp >= kp_min_orbit:
            better = z_cal > best_z_wave
            best_z_wave[better] = z_cal[better]
            best_kp_wave[better] = float(kp)

            hits = np.flatnonzero(z_cal >= z_thresh)
            if len(hits) > 0:
                # Local maxima within hits
                for p in hits:
                    val = float(z_cal[p])
                    if (p == 0 or val >= z_cal[p - 1]) and (p == n_pix - 1 or val >= z_cal[p + 1]):
                        raw_peaks.append((val, int(p), float(kp), float(local_mad[p])))

    # Deduplicate peaks using the exact Radon-butterfly envelope:
    # a strong signal at (p_kept, kp_kept) produces sidelobe echoes along
    # |p0 - p_kept| <= |kp - kp_kept| * max(|u_orb|) / dv_kms + pad.
    u_max = float(np.max(np.abs(u_orb)))
    raw_peaks.sort(key=lambda t: t[0], reverse=True)
    kept: list[tuple[float, int, float, float]] = []
    for item in raw_peaks:
        _, p0, kp, _ = item
        is_sidelobe = False
        for _, p_k, kp_k, _ in kept:
            butterfly_radius = max(dedup_px, int(np.ceil(abs(kp - kp_k) * u_max / cube.dv_kms)) + 10)
            if abs(p0 - p_k) <= butterfly_radius:
                is_sidelobe = True
                break
        if not is_sidelobe:
            kept.append(item)
            if len(kept) >= max_candidates:
                break

    vetted = [
        vet_candidate(
            cube=cube,
            u_orb=u_orb,
            p0=p0,
            kp_kms=kp,
            z_cal=zc,
            dist_pc=dist_pc,
            sys_rv_kms=sys_rv_kms,
            emp_mad=mad,
            raw_catg=raw_catg,
        )
        for zc, p0, kp, mad in kept
    ]
    cand_df = pd.DataFrame(vetted) if vetted else pd.DataFrame(
        columns=["p0", "wave_bary_A", "kp_kms", "z_cal", "z_loo1", "vet_pass"]
    )
    if len(cand_df) > 0:
        cand_df = cand_df.sort_values("z_cal", ascending=False).reset_index(drop=True)

    return ScanResult(
        kp_grid=np.asarray(kp_grid, dtype=np.float64),
        max_z_per_kp=max_z_per_kp,
        emp_mad_per_kp=emp_mad_per_kp,
        candidates=cand_df,
        best_z_wave=best_z_wave,
        best_kp_wave=best_kp_wave,
    )


def empirical_null_max_z(
    cube: ResidualCube,
    u_orb: np.ndarray,
    kp_grid: np.ndarray,
    kp_min_orbit: float = 4.0,
    n_trials: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Measure true empirical null max-Z distribution by scrambling epoch order of u_orb."""
    rng = np.random.default_rng(seed)
    n_ep, n_pix = cube.mf_num.shape
    orbit_kps = kp_grid[kp_grid >= kp_min_orbit]
    max_shift = int(np.ceil(np.max(np.abs(orbit_kps)) * np.max(np.abs(u_orb)) / cube.dv_kms)) + 3
    valid_lo = max_shift
    valid_hi = n_pix - max_shift

    null_max = np.zeros(n_trials, dtype=np.float64)
    for t in range(n_trials):
        u_perm = rng.permutation(u_orb)
        best = -np.inf
        for kp in orbit_kps:
            shifts = (float(kp) * u_perm) / cube.dv_kms
            z_raw, _, _ = _stack_one_kp(cube.mf_num, cube.mf_den, shifts, valid_lo, valid_hi)
            z_cal, _, _ = _chunked_mad_normalize(z_raw)
            m = float(np.max(z_cal))
            if m > best:
                best = m
        null_max[t] = best
    return null_max
