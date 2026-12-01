"""Mode 1: Non-Keplerian / Asymmetric Transit Morphology, Transit-Cloaking, and Variable-Depth Swarm Engine."""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from scipy.optimize import least_squares


def symmetric_transit_model(t: np.ndarray, t_c: float, depth: float, half_dur: float, edge_frac: float, u_ld: float) -> np.ndarray:
    """Strictly symmetric, smooth, limb-darkened transit profile around t_c.

    Captures box-shaped low-impact transits (edge_frac << 1), V-shaped grazing transits
    (edge_frac ~ 0.4), and quadratic-like limb-darkened curvature (u_ld in [0, 0.85])
    while guaranteeing exact symmetry M(t_c + x) == M(t_c - x).
    """
    h = max(half_dur, 1e-4)
    x = np.abs((t - t_c) / h)
    delta = max(edge_frac, 0.02)
    # Smooth symmetric box envelope (1 inside |x|<1, 0 outside)
    env = 0.5 * (np.tanh((1.0 - x) / delta) + 1.0)
    # Smooth symmetric limb-darkening dome inside the transit
    mu = np.sqrt(np.clip(1.0 - (x / (1.0 + 0.5 * delta)) ** 2, 0.0, 1.0))
    ld = 1.0 - u_ld * (1.0 - mu)
    return 1.0 - depth * env * ld


def _extract_transit_windows(
    lcs: list[dict[str, Any]],
    period_d: float,
    t0_bjd: float,
    dur_d: float,
    flux_key: str = "flux_pdc",
    err_key: str = "err_pdc",
    mask_primary_t0: float | None = None,
) -> list[dict[str, Any]]:
    """Extract locally detrended individual transit windows across all sectors."""
    windows: list[dict[str, Any]] = []
    half_win = max(2.5 * dur_d, 0.12)
    oot_lo = max(0.75 * dur_d, 0.025)

    for lc in lcs:
        t_bjd = lc["time_btjd"] + lc["bjd_offset"]
        f = lc[flux_key]
        e = lc[err_key]
        bkg = lc["sap_bkg"]
        c1 = lc["mom_c1"]
        c2 = lc["mom_c2"]
        desat = lc["desat_times"] + lc["bjd_offset"]

        if len(t_bjd) < 50:
            continue
        prim_ok = np.ones(len(t_bjd), dtype=bool)
        if mask_primary_t0 is not None:
            ph_p = ((t_bjd - mask_primary_t0 + 0.5 * period_d) % period_d) - 0.5 * period_d
            ph_s = ((t_bjd - (mask_primary_t0 + 0.5 * period_d) + 0.5 * period_d) % period_d) - 0.5 * period_d
            prim_ok = (np.abs(ph_p) > 0.75 * dur_d) & (np.abs(ph_s) > 0.75 * dur_d)

        k_min = int(np.floor((t_bjd[0] - t0_bjd) / period_d))
        k_max = int(np.ceil((t_bjd[-1] - t0_bjd) / period_d))

        for k in range(k_min, k_max + 1):
            tk = t0_bjd + k * period_d
            # Skip if a momentum dump sits right inside the transit window
            if len(desat) and np.any(np.abs(desat - tk) < 0.7 * dur_d + 0.03):
                continue
            m = (np.abs(t_bjd - tk) <= half_win) & prim_ok
            if m.sum() < 25:
                continue
            dt = t_bjd[m] - tk
            fw = f[m]
            ew = e[m]
            ok = np.isfinite(fw) & np.isfinite(ew) & (ew > 0)
            if ok.sum() < 25:
                continue
            dt, fw, ew = dt[ok], fw[ok], ew[ok]
            bkg_w = bkg[m][ok]
            c1_w = c1[m][ok]
            c2_w = c2[m][ok]

            left_oot = (dt <= -oot_lo) & (dt >= -half_win)
            right_oot = (dt >= oot_lo) & (dt <= half_win)
            in_tr = np.abs(dt) <= 0.55 * dur_d
            if left_oot.sum() < 6 or right_oot.sum() < 6 or in_tr.sum() < 4:
                continue

            # Robust local quadratic baseline fit on out-of-transit shoulders ONLY
            oot = left_oot | right_oot
            deg = 2 if oot.sum() >= 20 else 1
            try:
                # 1-pass sigma-clipped polyfit so an out-of-transit flare doesn't tilt the transit!
                p1 = np.polyfit(dt[oot], fw[oot], deg)
                r1 = fw[oot] - np.polyval(p1, dt[oot])
                mad1 = 1.4826 * float(np.median(np.abs(r1 - np.median(r1))))
                keep_oot = np.abs(r1 - np.median(r1)) <= max(3.5 * mad1, 1e-6)
                if keep_oot.sum() >= 10:
                    p = np.polyfit(dt[oot][keep_oot], fw[oot][keep_oot], deg)
                else:
                    p = p1
                base = np.polyval(p, dt)
            except Exception:  # noqa: BLE001
                continue
            if np.any(base <= 0) or not np.all(np.isfinite(base)):
                continue

            fn = fw / base
            en = ew / base
            # Empirical OOT scatter check
            oot_mad = 1.4826 * float(np.median(np.abs(fn[oot] - 1.0)))
            en_eff = np.maximum(en, oot_mad)

            # Local centroid and background deltas (in-transit vs OOT)
            c1_oot = c1_w[oot][np.isfinite(c1_w[oot])]
            c2_oot = c2_w[oot][np.isfinite(c2_w[oot])]
            c1_in = c1_w[in_tr][np.isfinite(c1_w[in_tr])]
            c2_in = c2_w[in_tr][np.isfinite(c2_w[in_tr])]
            dc1 = float(np.median(c1_in) - np.median(c1_oot)) if (len(c1_in) >= 3 and len(c1_oot) >= 6) else np.nan
            dc2 = float(np.median(c2_in) - np.median(c2_oot)) if (len(c2_in) >= 3 and len(c2_oot) >= 6) else np.nan
            sc1 = 1.4826 * float(np.median(np.abs(c1_oot - np.median(c1_oot)))) if len(c1_oot) >= 6 else np.nan
            sc2 = 1.4826 * float(np.median(np.abs(c2_oot - np.median(c2_oot)))) if len(c2_oot) >= 6 else np.nan

            bkg_oot = bkg_w[oot][np.isfinite(bkg_w[oot])]
            bkg_in = bkg_w[in_tr][np.isfinite(bkg_w[in_tr])]
            dbkg = float(np.median(bkg_in) - np.median(bkg_oot)) if (len(bkg_in) >= 3 and len(bkg_oot) >= 6) else np.nan
            sbkg = 1.4826 * float(np.median(np.abs(bkg_oot - np.median(bkg_oot)))) if len(bkg_oot) >= 6 else np.nan

            windows.append(
                {
                    "epoch": k,
                    "sector": lc["sector"],
                    "t_mid_bjd": tk,
                    "dt": dt,
                    "flux": fn,
                    "err": en_eff,
                    "dc1": dc1,
                    "dc2": dc2,
                    "sc1": sc1,
                    "sc2": sc2,
                    "dbkg": dbkg,
                    "sbkg": sbkg,
                }
            )
    return windows


def _compute_asym_and_cloak(
    dt: np.ndarray,
    resid: np.ndarray,
    err: np.ndarray,
    t_c: float,
    half_dur: float,
    n_bins: int = 12,
) -> tuple[float, float, float, float]:
    """Compute signed ingress-egress asymmetry Z, RMS antisymmetric Z, and in-transit cloaking bump Z."""
    x = (dt - t_c) / max(half_dur, 1e-4)
    # Bin symmetrically across (0, 1.35] on right (+) and [-1.35, 0) on left (-)
    edges = np.linspace(0.0, 1.35, n_bins + 1)
    a_vals = []
    a_vars = []
    for j in range(n_bins):
        lo, hi = edges[j], edges[j + 1]
        mr = (x >= lo) & (x < hi)
        ml = (x <= -lo) & (x > -hi)
        if mr.sum() < 2 or ml.sum() < 2:
            continue
        wr = 1.0 / (err[mr] ** 2)
        wl = 1.0 / (err[ml] ** 2)
        rr = float(np.sum(wr * resid[mr]) / np.sum(wr))
        rl = float(np.sum(wl * resid[ml]) / np.sum(wl))
        vr = 1.0 / float(np.sum(wr))
        vl = 1.0 / float(np.sum(wl))
        # Positive a = right side (egress) is LOWER than left side (ingress) => egress tail (like BD+05 4868 Ab)!
        a_vals.append(rl - rr)
        a_vars.append(vr + vl)

    if len(a_vals) < 4:
        return np.nan, np.nan, np.nan, np.nan

    av = np.asarray(a_vals)
    vv = np.asarray(a_vars)
    w = 1.0 / vv
    # Signed net ingress-vs-egress asymmetry Z-score (inverse-variance weighted)
    z_asym_signed = float(np.sum(w * av) / np.sqrt(np.sum(w)))
    # Unsigned multi-bin antisymmetric excess (catches oscillatory/louvered Arnold signatures too!)
    chi2_asym = float(np.sum((av**2) / vv))
    dof = len(av)
    z_asym_rms = float((chi2_asym - dof) / np.sqrt(2.0 * dof))
    asym_amp_ppm = float(np.sum(w * av) / np.sum(w)) * 1e6

    # In-transit cloaking / central brightening bump (Kipping & Teachey 2016):
    # scan a narrow positive window (width 0.35 * half_dur) inside |x| <= 0.85
    z_cloak = -np.inf
    for xc in np.linspace(-0.65, 0.65, 9):
        mc = np.abs(x - xc) <= 0.22
        if mc.sum() < 4:
            continue
        wc = 1.0 / (err[mc] ** 2)
        zc = float(np.sum(wc * resid[mc]) / np.sqrt(np.sum(wc)))
        if zc > z_cloak:
            z_cloak = zc
    if not np.isfinite(z_cloak):
        z_cloak = np.nan

    return z_asym_signed, z_asym_rms, asym_amp_ppm, z_cloak


def analyze_transit_morphology(
    lcs: list[dict[str, Any]],
    planet: dict[str, Any],
    n_null_phases: int = 8,
) -> dict[str, Any] | None:
    """Run Mode 1 (Asymmetry, Cloaking, Variable-Depth Swarms) with empirical phase-shifted null calibration."""
    period_d = float(planet["pl_orbper"])
    t0_bjd = float(planet["pl_tranmid"])
    dur_h = float(planet["pl_trandur"]) if np.isfinite(planet.get("pl_trandur", np.nan)) and float(planet.get("pl_trandur", 0)) > 0 else 2.5
    dur_d = np.clip(dur_h / 24.0, 0.02, 0.45)
    dep_init = float(planet["pl_trandep"]) / 100.0 if np.isfinite(planet.get("pl_trandep", np.nan)) and float(planet.get("pl_trandep", 0)) > 0 else 0.005
    dep_init = float(np.clip(dep_init, 1e-4, 0.25))

    if not (np.isfinite(period_d) and period_d > 0.2 and np.isfinite(t0_bjd)):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        windows = _extract_transit_windows(lcs, period_d, t0_bjd, dur_d, "flux_pdc", "err_pdc")
        if len(windows) < 2:
            return None

        dt_all = np.concatenate([w["dt"] for w in windows])
        f_all = np.concatenate([w["flux"] for w in windows])
        e_all = np.concatenate([w["err"] for w in windows])

        # Fit strictly symmetric limb-darkened model (re-centering t_c eliminates ephemeris-drift fake asymmetry!)
        h0 = 0.5 * dur_d
        max_shift = min(0.35 * dur_d, 0.08)

        def _res_fn(p: np.ndarray) -> np.ndarray:
            mod = symmetric_transit_model(dt_all, p[0], p[1], p[2], p[3], p[4])
            return (f_all - mod) / e_all

        p0 = np.array([0.0, dep_init, h0, 0.15, 0.35], dtype=np.float64)
        lo = np.array([-max_shift, 5e-5, 0.35 * h0, 0.02, 0.0], dtype=np.float64)
        hi = np.array([max_shift, 0.40, 2.2 * h0, 0.65, 0.90], dtype=np.float64)
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)

        fit = least_squares(_res_fn, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2.5, max_nfev=300)
        t_c, depth, half_dur, edge_frac, u_ld = [float(v) for v in fit.x]

        mod_all = symmetric_transit_model(dt_all, t_c, depth, half_dur, edge_frac, u_ld)
        resid_all = f_all - mod_all

        # Empirical error inflation from out-of-transit residuals (guards against underestimated SPOC errors)
        oot_mask = np.abs(dt_all - t_c) > 1.35 * half_dur
        if oot_mask.sum() >= 20:
            oot_std = 1.4826 * float(np.median(np.abs(resid_all[oot_mask])))
            med_err = float(np.median(e_all[oot_mask]))
            infl = max(1.0, oot_std / max(med_err, 1e-9))
        else:
            infl = 1.0
        e_cal = e_all * infl

        # Transit SNR check (only analyze cleanly detected transits!)
        in_m = np.abs(dt_all - t_c) <= half_dur
        transit_snr = float(np.sum((1.0 - mod_all[in_m]) / (e_cal[in_m] ** 2)) / np.sqrt(np.sum(1.0 / (e_cal[in_m] ** 2)))) if in_m.sum() >= 4 else 0.0
        if transit_snr < 8.0:
            return None

        z_asym_s, z_asym_rms, asym_ppm, z_cloak = _compute_asym_and_cloak(dt_all, resid_all, e_cal, t_c, half_dur)

        # Epoch-to-epoch depth variability & odd-even EB test!
        ep_depths = []
        ep_errs = []
        ep_parities = []
        for w in windows:
            mw = symmetric_transit_model(w["dt"], t_c, depth, half_dur, edge_frac, u_ld)
            tm = 1.0 - mw
            in_w = tm > 0.15 * depth
            if in_w.sum() < 3:
                continue
            ew = w["err"][in_w] * infl
            yw = 1.0 - w["flux"][in_w]
            tw = tm[in_w]
            denom = float(np.sum((tw / ew) ** 2))
            if denom <= 0:
                continue
            alpha = float(np.sum(tw * yw / (ew**2)) / denom)
            s_alpha = 1.0 / np.sqrt(denom)
            ep_depths.append(alpha)
            ep_errs.append(s_alpha)
            ep_parities.append(w["epoch"] % 2)

        rchi2_depth = np.nan
        max_ep_z = np.nan
        z_odd_even = np.nan
        if len(ep_depths) >= 3:
            ad = np.asarray(ep_depths)
            ae = np.asarray(ep_errs)
            w_ep = 1.0 / (ae**2)
            a_mean = float(np.sum(w_ep * ad) / np.sum(w_ep))
            rchi2_depth = float(np.sum(((ad - a_mean) / ae) ** 2) / (len(ad) - 1))
            max_ep_z = float(np.max(np.abs(ad - a_mean) / ae))
            par = np.asarray(ep_parities)
            if np.any(par == 0) and np.any(par == 1):
                m0 = par == 0
                m1 = par == 1
                d0 = float(np.sum(w_ep[m0] * ad[m0]) / np.sum(w_ep[m0]))
                d1 = float(np.sum(w_ep[m1] * ad[m1]) / np.sum(w_ep[m1]))
                v0 = 1.0 / float(np.sum(w_ep[m0]))
                v1 = 1.0 / float(np.sum(w_ep[m1]))
                z_odd_even = float(abs(d0 - d1) / np.sqrt(v0 + v1))

        # SAP confirmation check (does asymmetry / cloaking survive in raw SAP_FLUX?)
        z_asym_sap = np.nan
        z_cloak_sap = np.nan
        sap_wins = _extract_transit_windows(lcs, period_d, t0_bjd, dur_d, "flux_sap", "err_sap")
        if len(sap_wins) >= 2:
            dts = np.concatenate([w["dt"] for w in sap_wins])
            fs = np.concatenate([w["flux"] for w in sap_wins])
            es = np.concatenate([w["err"] for w in sap_wins])
            ms = symmetric_transit_model(dts, t_c, depth, half_dur, edge_frac, u_ld)
            rs = fs - ms
            oot_s = np.abs(dts - t_c) > 1.35 * half_dur
            infl_s = max(1.0, (1.4826 * float(np.median(np.abs(rs[oot_s])))) / max(float(np.median(es[oot_s])), 1e-9)) if oot_s.sum() >= 20 else 1.0
            z_asym_sap, _, _, z_cloak_sap = _compute_asym_and_cloak(dts, rs, es * infl_s, t_c, half_dur)

        # In-transit centroid shift & background vetting across all windows
        dc1s = np.array([w["dc1"] for w in windows if np.isfinite(w["dc1"]) and np.isfinite(w["sc1"]) and w["sc1"] > 0])
        sc1s = np.array([w["sc1"] for w in windows if np.isfinite(w["dc1"]) and np.isfinite(w["sc1"]) and w["sc1"] > 0])
        dc2s = np.array([w["dc2"] for w in windows if np.isfinite(w["dc2"]) and np.isfinite(w["sc2"]) and w["sc2"] > 0])
        sc2s = np.array([w["sc2"] for w in windows if np.isfinite(w["dc2"]) and np.isfinite(w["sc2"]) and w["sc2"] > 0])
        z_c1 = float(abs(np.median(dc1s)) / (np.median(sc1s) / np.sqrt(len(dc1s)))) if len(dc1s) >= 2 else np.nan
        z_c2 = float(abs(np.median(dc2s)) / (np.median(sc2s) / np.sqrt(len(dc2s)))) if len(dc2s) >= 2 else np.nan
        z_cent = float(np.hypot(z_c1, z_c2)) if (np.isfinite(z_c1) and np.isfinite(z_c2)) else np.nan

        dbkgs = np.array([w["dbkg"] for w in windows if np.isfinite(w["dbkg"]) and np.isfinite(w["sbkg"]) and w["sbkg"] > 0])
        sbkgs = np.array([w["sbkg"] for w in windows if np.isfinite(w["dbkg"]) and np.isfinite(w["sbkg"]) and w["sbkg"] > 0])
        z_bkg = float(abs(np.median(dbkgs)) / (np.median(sbkgs) / np.sqrt(len(dbkgs)))) if len(dbkgs) >= 2 else np.nan

        # Empirical phase-shifted out-of-transit null calibration (quadrature phases, primary/secondary masked!)
        null_asym_abs: list[float] = []
        null_cloak: list[float] = []
        null_phases = [0.20, 0.27, 0.34, 0.66, 0.73, 0.80]
        for phase_off in null_phases[: max(2, n_null_phases)]:
            nw = _extract_transit_windows(
                lcs, period_d, t0_bjd + phase_off * period_d, dur_d, "flux_pdc", "err_pdc", mask_primary_t0=t0_bjd + t_c
            )
            if len(nw) < 2:
                continue
            dtn = np.concatenate([w["dt"] for w in nw])
            fn = np.concatenate([w["flux"] for w in nw])
            en = np.concatenate([w["err"] for w in nw]) * infl
            zn_a, _, _, zn_c = _compute_asym_and_cloak(dtn, fn - 1.0, en, 0.0, half_dur)
            if np.isfinite(zn_a):
                null_asym_abs.append(abs(zn_a))
            if np.isfinite(zn_c):
                null_cloak.append(zn_c)

        null_asym_max = float(np.max(null_asym_abs)) if null_asym_abs else np.nan
        null_cloak_max = float(np.max(null_cloak)) if null_cloak else np.nan

        crowdsap = float(np.nanmedian([lc["crowdsap"] for lc in lcs]))

        return {
            "pl_name": str(planet["pl_name"]),
            "hostname": str(planet["hostname"]),
            "tic_int": int(planet["tic_int"]),
            "n_sectors": len(lcs),
            "n_transits": len(windows),
            "period_d": period_d,
            "tmag": float(planet.get("sy_tmag", np.nan)),
            "crowdsap": crowdsap,
            "fit_dt_min": t_c * 1440.0,
            "fit_depth_ppm": depth * 1e6,
            "fit_dur_hr": 2.0 * half_dur * 24.0,
            "fit_edge_frac": edge_frac,
            "transit_snr": transit_snr,
            "err_infl": infl,
            "z_asym_signed": z_asym_s,
            "z_asym_rms": z_asym_rms,
            "asym_ppm": asym_ppm,
            "z_asym_sap": z_asym_sap,
            "null_asym_max": null_asym_max,
            "z_cloak": z_cloak,
            "z_cloak_sap": z_cloak_sap,
            "null_cloak_max": null_cloak_max,
            "rchi2_depth": rchi2_depth,
            "max_ep_z": max_ep_z,
            "z_odd_even": z_odd_even,
            "z_cent": z_cent,
            "z_bkg": z_bkg,
        }
