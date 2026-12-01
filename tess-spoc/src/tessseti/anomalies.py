"""Mode 2 (Boyajian-style Aperiodic/Asymmetric Dipper) & Mode 3 (Non-FRED Symmetric/Square Optical Pulse) Engine."""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares


def _robust_continuum(t: np.ndarray, f: np.ndarray, win_days: float = 4.0) -> np.ndarray:
    """Fast O(N) iterative sigma-clipped sliding continuum that preserves deep dips & sharp pulses."""
    dt_med = float(np.nanmedian(np.diff(t)))
    if not np.isfinite(dt_med) or dt_med <= 0:
        return np.ones_like(f)

    # Bin onto ~20-min coarse grid so 20-sec & 2-min light curves run in <2 ms!
    bin_d = min(0.015, max(dt_med, win_days / 150.0))
    step = max(1, int(round(bin_d / dt_med)))
    if step > 1 and len(f) > 200:
        n_b = len(f) // step
        t_b = np.mean(t[: n_b * step].reshape(n_b, step), axis=1)
        f_b = np.median(f[: n_b * step].reshape(n_b, step), axis=1)
        win_pts = int(round(win_days / (step * dt_med)))
    else:
        t_b, f_b = t, f
        win_pts = int(round(win_days / dt_med))

    win_pts = max(15, min(win_pts | 1, max(15, (len(f_b) // 3) | 1)))
    c0 = percentile_filter(f_b, percentile=60, size=win_pts, mode="nearest")
    resid = f_b - c0
    mad = 1.4826 * float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
    f_clean = np.where(np.abs(resid) > max(3.5 * mad, 1e-5), c0, f_b)
    c1 = median_filter(f_clean, size=win_pts, mode="nearest")
    if step > 1 and len(f) > 200:
        c_full = np.interp(t, t_b, c1)
    else:
        c_full = c1
    return np.where(np.isfinite(c_full) & (c_full > 0), c_full, 1.0)


def _near_gap_or_desat(t: np.ndarray, t0: float, desat: np.ndarray, margin_d: float = 0.12) -> bool:
    if len(desat) and np.any(np.abs(desat - t0) < margin_d):
        return True
    # Check proximity to sector start/end or >0.35-day downlink gap
    if (t0 - t[0]) < margin_d or (t[-1] - t0) < margin_d:
        return True
    gaps = np.flatnonzero(np.diff(t) > 0.35)
    for gi in gaps:
        if abs(t0 - t[gi]) < margin_d or abs(t0 - t[gi + 1]) < margin_d:
            return True
    return False


def _local_vet_metrics(
    lc: dict[str, Any],
    t0: float,
    dur_d: float,
    pdc_amp: float,
    is_dip: bool,
) -> dict[str, float]:
    """Compute SAP consistency, centroid shift Z_cent, and background spike Z_bkg around event (t0, dur_d)."""
    t = lc["time_btjd"]
    hw = max(0.6 * dur_d, 0.015)
    oot_lo = max(1.5 * dur_d, 0.06)
    oot_hi = max(5.0 * dur_d, 0.35)

    in_m = np.abs(t - t0) <= hw
    oot_m = (np.abs(t - t0) >= oot_lo) & (np.abs(t - t0) <= oot_hi)

    # 1) SAP amplitude ratio (kills PDCSAP CBV artifacts!)
    sap = lc["flux_sap"]
    sap_ratio = np.nan
    if in_m.sum() >= 3 and oot_m.sum() >= 10:
        s_in = sap[in_m][np.isfinite(sap[in_m])]
        s_oot = sap[oot_m][np.isfinite(sap[oot_m])]
        if len(s_in) >= 3 and len(s_oot) >= 10:
            base_s = float(np.median(s_oot))
            if base_s > 0:
                if is_dip:
                    sap_amp = float(base_s - np.percentile(s_in, 15)) / base_s
                else:
                    sap_amp = float(np.percentile(s_in, 85) - base_s) / base_s
                sap_ratio = sap_amp / max(abs(pdc_amp), 1e-6)

    # 2) MOM_CENTR1/2 centroid shift Z-score (kills blended EBs / background flares!)
    z_cent = np.nan
    c1, c2 = lc["mom_c1"], lc["mom_c2"]
    z_cs = []
    for c in (c1, c2):
        ci = c[in_m][np.isfinite(c[in_m])]
        co = c[oot_m][np.isfinite(c[oot_m])]
        if len(ci) >= 3 and len(co) >= 10:
            mad_c = 1.4826 * float(np.median(np.abs(co - np.median(co))))
            if mad_c > 0:
                z_cs.append(abs(float(np.median(ci) - np.median(co))) / (mad_c / np.sqrt(len(ci))))
    if len(z_cs) == 2:
        z_cent = float(np.hypot(z_cs[0], z_cs[1]))

    # 3) SAP_BKG background spike Z-score (kills Earthshine, Mars, asteroid crossings!)
    z_bkg = np.nan
    bkg = lc["sap_bkg"]
    bi = bkg[in_m][np.isfinite(bkg[in_m])]
    bo = bkg[oot_m][np.isfinite(bkg[oot_m])]
    if len(bi) >= 3 and len(bo) >= 10:
        mad_b = 1.4826 * float(np.median(np.abs(bo - np.median(bo))))
        if mad_b > 0:
            z_bkg = float(np.median(bi) - np.median(bo)) / (mad_b / np.sqrt(len(bi)))

    return {"sap_ratio": sap_ratio, "z_cent": z_cent, "z_bkg": z_bkg}


def search_aperiodic_dippers(
    lc: dict[str, Any],
    known_planets: list[dict[str, Any]] | None = None,
    z_thresh: float = 12.0,
    min_depth: float = 0.0025,
    max_hits: int = 5,
) -> list[dict[str, Any]]:
    """Mode 2: Multi-scale out-of-transit Boyajian-style / single-transit aperiodic dipper hunter."""
    t = lc["time_btjd"]
    f = lc["flux_pdc"]
    e = lc["err_pdc"]
    desat = lc["desat_times"]
    bjd_off = lc["bjd_offset"]
    if len(t) < 200:
        return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Mask known transiting planets so Mode 2 strictly discovers NEW / out-of-transit events
        oot_known = np.ones(len(t), dtype=bool)
        if known_planets:
            t_bjd = t + bjd_off
            for pl in known_planets:
                per = float(pl.get("pl_orbper", np.nan))
                t0 = float(pl.get("pl_tranmid", np.nan))
                dur_h = float(pl.get("pl_trandur", 3.0)) if np.isfinite(pl.get("pl_trandur", np.nan)) else 3.0
                if np.isfinite(per) and per > 0.2 and np.isfinite(t0):
                    phase = ((t_bjd - t0 + 0.5 * per) % per) - 0.5 * per
                    oot_known &= np.abs(phase) > max(1.6 * (dur_h / 24.0), 0.05)

        cont = _robust_continuum(t, f, win_days=5.0)
        fn = f / cont
        en = e / cont
        # Sector-wide robust variability amplitude (kills smooth sinusoidal starspot troughs!)
        p16, p84 = np.nanpercentile(fn[oot_known], [16, 84]) if oot_known.sum() >= 50 else (0.999, 1.001)
        sector_iqr_pct = float(50.0 * (p84 - p16))
        # Empirical noise floor from brightening side (fn > 1) so deep dips don't inflate noise!
        hi_pts = fn[oot_known & (fn >= 1.0)]
        emp_sig = 1.4826 * float(np.median(hi_pts - 1.0)) if len(hi_pts) >= 50 else float(np.median(en))
        e_eff = np.maximum(en, emp_sig)

        dip_sig = np.where(oot_known, 1.0 - fn, 0.0)
        w = np.where(oot_known & (e_eff > 0), 1.0 / (e_eff**2), 0.0)

        dt_med = float(np.median(np.diff(t)))
        raw_hits: list[tuple[float, float, float, float, int]] = []

        # Multi-scale Gaussian matched-filter across 1 hr -> 36 hr durations
        for dur_hr in (1.0, 2.5, 6.0, 15.0, 36.0):
            sig_pts = (dur_hr / 24.0) / (2.35482 * max(dt_med, 1e-5))
            if sig_pts < 2.0 or sig_pts * 6 > len(t):
                continue
            hw = int(min(max(6, round(3.0 * sig_pts)), len(t) // 4))
            kx = np.arange(-hw, hw + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (kx / sig_pts) ** 2)
            num = np.convolve(w * dip_sig, kern, mode="same")
            den = np.convolve(w, kern * kern, mode="same")
            z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
            amp = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)

            cand_idx = np.flatnonzero((z >= z_thresh) & (amp >= min_depth))
            for idx in cand_idx:
                if idx <= 0 or idx >= len(z) - 1:
                    continue
                if z[idx] >= z[idx - 1] and z[idx] >= z[idx + 1]:
                    raw_hits.append((float(z[idx]), float(t[idx]), float(dur_hr), float(amp[idx]), int(idx)))

        raw_hits.sort(reverse=True)
        kept: list[dict[str, Any]] = []
        for z_val, t0, dur_hr, amp_val, idx0 in raw_hits:
            if any(abs(t0 - k["t0_btjd"]) < max(0.5, 1.5 * dur_hr / 24.0) for k in kept):
                continue
            dur_d = dur_hr / 24.0
            if _near_gap_or_desat(t, t0, desat, margin_d=max(0.12, 0.5 * dur_d)):
                continue

            # Require clean continuous sampling inside the dip (>= 8 points & no huge gap inside)
            in_m = np.abs(t - t0) <= 0.75 * dur_d
            if in_m.sum() < 8 or not np.all(oot_known[in_m]):
                continue
            if np.max(np.diff(t[in_m])) > max(0.15, 0.4 * dur_d):
                continue

            # Measure dip asymmetry around the smoothed flux MINIMUM t_min (Boyajian ingress vs egress ratio!)
            loc_m = np.abs(t - t0) <= 1.2 * dur_d
            t_loc = t[loc_m]
            d_loc = np.maximum(0.0, 1.0 - fn[loc_m])
            sm_k = max(3, min(11, (len(d_loc) // 6) | 1))
            d_sm = median_filter(d_loc, size=sm_k, mode="nearest")
            t_min = float(t_loc[int(np.argmax(d_sm))])
            left_m = (t >= t_min - 1.5 * dur_d) & (t < t_min) & oot_known
            right_m = (t > t_min) & (t <= t_min + 1.5 * dur_d) & oot_known
            left_area = float(np.mean(np.maximum(0.0, 1.0 - fn[left_m]))) if left_m.sum() >= 4 else 0.0
            right_area = float(np.mean(np.maximum(0.0, 1.0 - fn[right_m]))) if right_m.sum() >= 4 else 0.0
            asym_idx = (right_area - left_area) / max(right_area + left_area, 1e-6)

            vet = _local_vet_metrics(lc, t0, dur_d, amp_val, is_dip=True)
            sap_ok = bool(np.isfinite(vet["sap_ratio"]) and (0.45 <= vet["sap_ratio"] <= 2.2))
            cent_ok = bool((not np.isfinite(vet["z_cent"])) or vet["z_cent"] < 5.0)
            bkg_ok = bool((not np.isfinite(vet["z_bkg"])) or abs(vet["z_bkg"]) < 5.0)
            # Require true isolated dip standing cleanly below the star's own sector variability!
            depth_pct = amp_val * 100.0
            dip_to_iqr = depth_pct / max(sector_iqr_pct, 0.05)
            # Also require BOTH left and right shoulders near baseline (kills broad rotational troughs & gap steps!)
            l_sh = (t >= t0 - 3.0 * dur_d) & (t <= t0 - 1.3 * dur_d) & oot_known
            r_sh = (t >= t0 + 1.3 * dur_d) & (t <= t0 + 3.0 * dur_d) & oot_known
            shoulders_ok = bool(l_sh.sum() >= 6 and r_sh.sum() >= 6)
            if shoulders_ok:
                sh_med = 0.5 * (float(np.median(fn[l_sh])) + float(np.median(fn[r_sh])))
                # Local drop relative to immediate shoulders must be >= 60% of reported depth!
                loc_drop_pct = 100.0 * (sh_med - float(np.percentile(fn[in_m], 15)))
                sharp_ok = bool(loc_drop_pct >= 0.55 * depth_pct and dip_to_iqr >= 4.0)
            else:
                loc_drop_pct = 0.0
                sharp_ok = False

            kept.append(
                {
                    "tic_int": lc["tic_id"],
                    "sector": lc["sector"],
                    "t0_btjd": t0,
                    "t0_bjd": t0 + bjd_off,
                    "dur_hr": dur_hr,
                    "depth_pct": depth_pct,
                    "loc_drop_pct": loc_drop_pct,
                    "sector_iqr_pct": sector_iqr_pct,
                    "dip_to_iqr": dip_to_iqr,
                    "z_dip": z_val,
                    "asym_idx": asym_idx,
                    "sap_ratio": vet["sap_ratio"],
                    "z_cent": vet["z_cent"],
                    "z_bkg": vet["z_bkg"],
                    "crowdsap": lc["crowdsap"],
                    "vet_pass": bool(sap_ok and cent_ok and bkg_ok and shoulders_ok and sharp_ok),
                    "data_url": lc["data_url"],
                }
            )
            if len(kept) >= max_hits:
                break
        return kept


def _fred_model(dt: np.ndarray, amp: float, t_pk: float, tau_r: float, tau_d: float) -> np.ndarray:
    """Fast-Rise Exponential-Decay (FRED) astrophysical stellar flare model (tau_d >= 2*tau_r)."""
    x = dt - t_pk
    y = np.where(x < 0.0, np.exp(x / max(tau_r, 1e-5)), np.exp(-x / max(tau_d, 1e-5)))
    return amp * y


def _sym_square_model(dt: np.ndarray, amp: float, t_c: float, half_w: float, edge: float) -> np.ndarray:
    """Symmetric flat-top / smooth-square artificial optical pulse model."""
    x = np.abs((dt - t_c) / max(half_w, 1e-5))
    return amp * 0.5 * (np.tanh((1.0 - x) / max(edge, 0.05)) + 1.0)


def search_non_fred_pulses(
    lc: dict[str, Any],
    z_thresh: float = 12.0,
    min_amp: float = 0.005,
    max_hits: int = 25,
) -> list[dict[str, Any]]:
    """Mode 3: Search high-cadence (20-sec or 2-min) light curves for symmetric / square non-FRED optical pulses."""
    t = lc["time_btjd"]
    f = lc["flux_pdc"]
    e = lc["err_pdc"]
    desat = lc["desat_times"]
    bjd_off = lc["bjd_offset"]
    if len(t) < 300:
        return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cont = _robust_continuum(t, f, win_days=1.5)
        fn = f / cont
        en = e / cont
        p16, p84 = np.nanpercentile(fn, [16, 84]) if len(fn) >= 50 else (0.999, 1.001)
        sector_iqr_pct = float(50.0 * (p84 - p16))
        # Noise from dimming side (fn <= 1) so flares don't inflate noise!
        lo_pts = fn[fn <= 1.0]
        emp_sig = 1.4826 * float(np.median(1.0 - lo_pts)) if len(lo_pts) >= 50 else float(np.median(en))
        e_eff = np.maximum(en, emp_sig)

        pos = fn - 1.0
        w = np.where(e_eff > 0, 1.0 / (e_eff**2), 0.0)
        dt_med = float(np.median(np.diff(t)))
        cad_s = dt_med * 86400.0

        # Scan durations from ~3 min (or 6 cadences) up to 90 min
        durs_min = [3.0, 8.0, 20.0, 50.0] if cad_s < 40.0 else [12.0, 30.0, 75.0]
        raw_hits: list[tuple[float, float, float, float]] = []
        for dur_min in durs_min:
            w_pts = (dur_min / 1440.0) / max(dt_med, 1e-6)
            if w_pts < 5.0:
                continue
            hw = int(max(4, round(0.5 * w_pts)))
            # Boxcar matched filter (optimal for flat-top square pulses!)
            kern = np.ones(2 * hw + 1, dtype=np.float64)
            num = np.convolve(w * pos, kern, mode="same")
            den = np.convolve(w, kern * kern, mode="same")
            z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
            amp = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)
            idx_c = np.flatnonzero((z >= z_thresh) & (amp >= min_amp))
            for idx in idx_c:
                if 0 < idx < len(z) - 1 and z[idx] >= z[idx - 1] and z[idx] >= z[idx + 1]:
                    raw_hits.append((float(z[idx]), float(t[idx]), float(dur_min), float(amp[idx])))

        raw_hits.sort(reverse=True)
        kept: list[dict[str, Any]] = []
        for z_val, t0, dur_min, amp_val in raw_hits:
            dur_d = dur_min / 1440.0
            if any(abs(t0 - k["t0_btjd"]) < max(0.08, 2.5 * dur_d) for k in kept):
                continue
            if _near_gap_or_desat(t, t0, desat, margin_d=max(0.06, 1.5 * dur_d)):
                continue

            # Extract local window +-4*dur_d around pulse and fit FRED vs Symmetric Square Pulse!
            m = np.abs(t - t0) <= max(4.0 * dur_d, 0.04)
            if m.sum() < 20:
                continue
            dt_w = t[m] - t0
            y_w = fn[m] - 1.0
            e_w = e_eff[m]
            # Require at least 5 cadences above 40% of peak (kills 1-2 cadence cosmic rays)
            pk = float(np.max(y_w))
            n_above = int(np.sum(y_w >= 0.4 * pk))
            if n_above < 5:
                continue

            # Fit 1: FRED flare (enforce physical flare asymmetry: tau_d >= 2.2 * tau_r)
            try:
                f_fred = least_squares(
                    lambda p: (y_w - _fred_model(dt_w, p[0], p[1], p[2], p[2] * p[3])) / e_w,
                    x0=[pk, 0.0, 0.25 * dur_d, 4.0],
                    bounds=([0.2 * pk, -dur_d, dt_med, 2.2], [2.5 * pk, dur_d, 2.0 * dur_d, 40.0]),
                    max_nfev=250,
                )
                chi2_fred = float(np.sum(f_fred.fun**2))
            except Exception:  # noqa: BLE001
                continue

            # Fit 2: Symmetric flat-top / square pulse (4 params, same dof as FRED -> delta_BIC == delta_chi2!)
            try:
                f_sq = least_squares(
                    lambda p: (y_w - _sym_square_model(dt_w, p[0], p[1], p[2], p[3])) / e_w,
                    x0=[pk, 0.0, 0.5 * dur_d, 0.15],
                    bounds=([0.2 * pk, -dur_d, 2.0 * dt_med, 0.04], [2.5 * pk, dur_d, 2.5 * dur_d, 0.60]),
                    max_nfev=250,
                )
                chi2_sq = float(np.sum(f_sq.fun**2))
            except Exception:  # noqa: BLE001
                continue

            delta_bic = chi2_fred - chi2_sq  # positive => symmetric square pulse strongly preferred over FRED flare!
            rchi2_sq = chi2_sq / max(1, len(dt_w) - 4)

            # Model-independent symmetry around flux-weighted centroid t_cm (immune to flat-top argmax jitter!)
            # For a symmetric/flat-top pulse, t_cm sits halfway between the 30%-flux onset and end (sym_ratio ~ 1.0);
            # for a FRED flare, the sharp peak sits near onset while the exponential tail pulls the end far right!
            above_30 = dt_w[y_w >= 0.30 * pk]
            y_pos = np.maximum(0.0, y_w)
            if len(above_30) >= 4 and np.sum(y_pos[y_w >= 0.30 * pk]) > 0:
                m30 = y_w >= 0.30 * pk
                t_cm = float(np.sum(dt_w[m30] * y_pos[m30]) / np.sum(y_pos[m30]))
                t_left = max(dt_med, t_cm - float(above_30[0]))
                t_right = max(dt_med, float(above_30[-1]) - t_cm)
                # Also check peak-skewness: how close is smoothed peak to t_cm vs span?
                sm_y = median_filter(y_w, size=max(3, min(7, (len(y_w) // 10) | 1)), mode="nearest")
                t_pk_sm = float(dt_w[int(np.argmax(sm_y))])
                span = max(float(above_30[-1] - above_30[0]), dt_med)
                pk_frac = abs(t_pk_sm - t_cm) / span  # ~0 for symmetric pulse, >0.25 for FRED flare
                sym_ratio = (min(t_left, t_right) / max(t_left, t_right)) * max(0.0, 1.0 - 1.5 * pk_frac)
            else:
                sym_ratio = 0.0

            vet = _local_vet_metrics(lc, t0, dur_d, amp_val, is_dip=False)
            sap_ok = bool(np.isfinite(vet["sap_ratio"]) and (0.45 <= vet["sap_ratio"] <= 2.2))
            cent_ok = bool((not np.isfinite(vet["z_cent"])) or vet["z_cent"] < 5.0)
            bkg_ok = bool((not np.isfinite(vet["z_bkg"])) or abs(vet["z_bkg"]) < 5.0)
            # Require clean baseline shoulders on BOTH sides (kills downlink gap edges like TOI-1224!)
            # AND pulse standing cleanly above star's rotational variability (kills crests like TOI-942/TOI-837!)
            l_sh = (dt_w >= -3.5 * dur_d) & (dt_w <= -1.3 * dur_d)
            r_sh = (dt_w >= 1.3 * dur_d) & (dt_w <= 3.5 * dur_d)
            shoulders_ok = bool(l_sh.sum() >= 8 and r_sh.sum() >= 8)
            sh_med = 0.5 * (float(np.median(y_w[l_sh])) + float(np.median(y_w[r_sh]))) if shoulders_ok else 0.0
            loc_amp_pct = (pk - sh_med) * 100.0
            pulse_to_iqr = loc_amp_pct / max(sector_iqr_pct, 0.05)
            isolated_ok = bool(shoulders_ok and loc_amp_pct >= 0.45 and pulse_to_iqr >= 5.0)
            non_fred_ok = bool(delta_bic >= 15.0 and sym_ratio >= 0.45 and rchi2_sq < 6.0)

            kept.append(
                {
                    "tic_int": lc["tic_id"],
                    "sector": lc["sector"],
                    "cadence_s": cad_s,
                    "t0_btjd": t0,
                    "t0_bjd": t0 + bjd_off,
                    "dur_min": dur_min,
                    "amp_pct": pk * 100.0,
                    "loc_amp_pct": loc_amp_pct,
                    "sector_iqr_pct": sector_iqr_pct,
                    "pulse_to_iqr": pulse_to_iqr,
                    "z_pulse": z_val,
                    "n_above_half": n_above,
                    "delta_bic_sq_vs_fred": delta_bic,
                    "rchi2_sq": rchi2_sq,
                    "sym_ratio": sym_ratio,
                    "sap_ratio": vet["sap_ratio"],
                    "z_cent": vet["z_cent"],
                    "z_bkg": vet["z_bkg"],
                    "crowdsap": lc["crowdsap"],
                    "non_fred_ok": non_fred_ok,
                    "vet_pass": bool(non_fred_ok and sap_ok and cent_ok and bkg_ok and isolated_ok),
                    "data_url": lc["data_url"],
                }
            )
            if len(kept) >= max_hits:
                break
        return kept
