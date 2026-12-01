"""End-to-end physical laser injection-recovery calibration directly into raw ESPRESSO fluxes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lasertomo.residuals import C_KMS, build_residuals, lsf_kernel
from lasertomo.tomography import ERG_S_TO_W, PC_TO_CM, eirp_to_tx_power_w, scan_kp_lambda


def inject_orbiting_lasers(
    wave: np.ndarray,
    flux: np.ndarray,
    u_orb: np.ndarray,
    injections: list[dict],
    dist_pc: float,
    dv_kms: float = 0.5,
    spec_res: float = 140000.0,
) -> np.ndarray:
    """Inject unresolved Gaussian monochromatic lasers into RAW flux cube before residual cleaning.

    Each injection dict specifies:
      - wave_bary_A: rest barycentric wavelength (Angstrom)
      - kp_kms: planetary orbital velocity semi-amplitude (km/s)
      - eirp_w: Effective Isotropic Radiated Power (Watts)
    """
    out = flux.astype(np.float32, copy=True)
    n_ep, n_pix = out.shape
    sigma_px = (C_KMS / spec_res) / (2.354820045 * dv_kms)
    half = max(6, int(np.ceil(5.0 * sigma_px)))
    _, kern_sum = lsf_kernel(sigma_px)
    d_cm = dist_pc * PC_TO_CM

    for inj in injections:
        w0 = float(inj["wave_bary_A"])
        kp = float(inj["kp_kms"])
        eirp_w = float(inj["eirp_w"])
        p0 = int(np.searchsorted(wave, w0))
        if p0 < half + 100 or p0 >= n_pix - half - 100:
            continue
        # Integrated line flux in erg cm^-2 s^-1
        f_line = (eirp_w / ERG_S_TO_W) / (4.0 * np.pi * d_cm**2)
        dlambda_px = wave[p0] * (dv_kms / C_KMS)
        peak_flam = f_line / (dlambda_px * kern_sum)

        shifts = (kp * u_orb) / dv_kms
        for i in range(n_ep):
            center = p0 + float(shifts[i])
            lo = max(0, int(np.floor(center)) - half)
            hi = min(n_pix, int(np.ceil(center)) + half + 1)
            px = np.arange(lo, hi, dtype=np.float64)
            prof = peak_flam * np.exp(-0.5 * ((px - center) / sigma_px) ** 2)
            out[i, lo:hi] += prof.astype(np.float32)

    return out


def run_injection_recovery(
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    good: np.ndarray,
    bjd: np.ndarray,
    berv_kms: np.ndarray,
    u_orb: np.ndarray,
    kp_grid: np.ndarray,
    dist_pc: float,
    sys_rv_kms: float = 0.0,
    dv_kms: float = 0.5,
    spec_res: float = 140000.0,
    eirp_grid_w: list[float] | None = None,
    wave_bands_A: list[float] | None = None,
    kp_inject_kms: float = 30.0,
    z_detect: float = 6.0,
    raw_catg: np.ndarray | None = None,
) -> pd.DataFrame:
    """Run end-to-end injection-recovery across wavelength bands and EIRP levels.

    Injects well-separated lines simultaneously per EIRP level (spaced >= 400 A apart so they
    cannot interfere with continuum normalization or PCA), rebuilds the ENTIRE residual pipeline
    from scratch, runs the Kp-lambda0 scan + vetting, and records recovered Z and completeness.
    """
    if eirp_grid_w is None:
        eirp_grid_w = [1e14, 3e14, 1e15, 3e15, 1e16, 3e16, 1e17]
    if wave_bands_A is None:
        wave_bands_A = [4450.0, 5050.0, 5550.0, 6050.0, 6650.0, 7150.0, 7550.0]

    rows: list[dict] = []
    for eirp_w in eirp_grid_w:
        injs = [
            {"wave_bary_A": w0, "kp_kms": kp_inject_kms, "eirp_w": eirp_w}
            for w0 in wave_bands_A
        ]
        flux_inj = inject_orbiting_lasers(
            wave=wave,
            flux=flux,
            u_orb=u_orb,
            injections=injs,
            dist_pc=dist_pc,
            dv_kms=dv_kms,
            spec_res=spec_res,
        )
        cube_inj = build_residuals(
            wave=wave,
            flux=flux_inj,
            err=err,
            good=good,
            bjd=bjd,
            berv_kms=berv_kms,
            dv_kms=dv_kms,
            spec_res=spec_res,
        )
        res = scan_kp_lambda(
            cube=cube_inj,
            u_orb=u_orb,
            kp_grid=kp_grid,
            dist_pc=dist_pc,
            sys_rv_kms=sys_rv_kms,
            z_thresh=z_detect,
            max_candidates=200,
            raw_catg=raw_catg,
        )

        # Match each injected line to candidates within +-10 px and +-5 km/s
        for inj in injs:
            w0 = inj["wave_bary_A"]
            p0 = int(np.searchsorted(wave, w0))
            rec_z = float(res.best_z_wave[max(0, p0 - 6) : min(len(wave), p0 + 7)].max())
            hit = pd.DataFrame()
            if len(res.candidates) > 0:
                hit = res.candidates[
                    (np.abs(res.candidates["p0"] - p0) <= 10)
                    & (np.abs(res.candidates["kp_kms"] - kp_inject_kms) <= 5.0)
                ]
            recovered = len(hit) > 0
            vet_passed = bool(hit.iloc[0]["vet_pass"]) if recovered else False
            rec_eirp = float(hit.iloc[0]["eirp_w"]) if recovered else np.nan
            rec_kp = float(hit.iloc[0]["kp_kms"]) if recovered else np.nan
            rows.append(
                {
                    "wave_A": w0,
                    "kp_inj_kms": kp_inject_kms,
                    "eirp_inj_w": eirp_w,
                    "tx10m_inj_w": float(eirp_to_tx_power_w(eirp_w, w0, dish_m=10.0)),
                    "peak_z_cal": rec_z,
                    "recovered": recovered,
                    "vet_passed": vet_passed,
                    "kp_rec_kms": rec_kp,
                    "eirp_rec_w": rec_eirp,
                    "flux_recovery_frac": (rec_eirp / eirp_w) if np.isfinite(rec_eirp) else np.nan,
                }
            )
    return pd.DataFrame(rows)
