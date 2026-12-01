"""Chemical-twin differential anomaly analysis (Modes C1, C2, C3) with empirical error calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Lodders (2003, ApJ 591, 1220, Table 8) 50% solar-nebula condensation temperatures (K)
TC_LODDERS_K: dict[str, float] = {
    "c": 40.0,
    "n": 123.0,
    "o": 180.0,
    "zn": 726.0,
    "rb": 800.0,
    "na": 958.0,
    "k": 1006.0,
    "cu": 1037.0,
    "li": 1142.0,
    "mn": 1158.0,
    "cr": 1296.0,
    "si": 1310.0,
    "fe": 1334.0,
    "mg": 1336.0,
    "co": 1352.0,
    "ni": 1353.0,
    "eu": 1356.0,
    "v": 1429.0,
    "ba": 1455.0,
    "sr": 1464.0,
    "ce": 1478.0,
    "ca": 1517.0,
    "ru": 1551.0,
    "la": 1578.0,
    "ti": 1582.0,
    "mo": 1590.0,
    "sm": 1590.0,
    "nd": 1602.0,
    "al": 1653.0,
    "sc": 1659.0,
    "y": 1659.0,
    "zr": 1741.0,
}

# Bulk baseline elements (alpha + iron-peak + odd-Z) used to confirm birth-cloud chemical identity
BULK_ELEMENTS = ["mg", "si", "ca", "ti", "cr", "ni", "mn", "co", "al", "na", "sc", "v"]

# Heavy / neutron-capture / lanthanide / fissile-daughter elements
S_PROCESS_ELEMENTS = ["sr", "y", "zr", "ba", "la", "ce"]
R_EXOTIC_ELEMENTS = ["rb", "mo", "ru", "nd", "sm", "eu"]
HEAVY_ELEMENTS = ["rb", "sr", "y", "zr", "mo", "ru", "ba", "la", "ce", "nd", "sm", "eu"]

# Refractory/volatile rock-forming elements for condensation-temperature (Tc) planet-engulfment fits
TC_FIT_ELEMENTS = [
    "zn", "na", "k", "cu", "mn", "cr", "si", "fe", "mg", "co", "ni", "v", "ca", "ti", "al", "sc", "y", "zr",
]


def calibrate_empirical_twin_scatter(twins_df: pd.DataFrame, elements: list[str]) -> dict[str, float]:
    """Compute robust empirical 1-sigma differential scatter (1.4826 * MAD) per element across clean twins.

    Crucial guard against underestimated formal pipeline uncertainties in rare-element lines!
    """
    emp: dict[str, float] = {}
    for el in elements:
        c1, c2 = f"{el}_fe_1", f"{el}_fe_2"
        f1, f2 = f"flag_{el}_fe_1", f"flag_{el}_fe_2"
        if c1 not in twins_df.columns or c2 not in twins_df.columns:
            continue
        ok = (
            np.isfinite(twins_df[c1].to_numpy(float))
            & np.isfinite(twins_df[c2].to_numpy(float))
            & (twins_df[f1].to_numpy(float) == 0)
            & (twins_df[f2].to_numpy(float) == 0)
        )
        if int(ok.sum()) < 15:
            emp[el] = 0.12
            continue
        diff = twins_df.loc[ok, c1].to_numpy(float) - twins_df.loc[ok, c2].to_numpy(float)
        med = float(np.median(diff))
        mad_sig = 1.4826 * float(np.median(np.abs(diff - med)))
        emp[el] = max(mad_sig, 0.025)
    return emp


def fit_tc_slope(
    deltas_xh: dict[str, float],
    errs_xh: dict[str, float],
    min_tc: float = 700.0,
) -> dict[str, float]:
    """Weighted linear regression of Delta[X/H] vs condensation temperature Tc (per 1000 K).

    Returns slope (dex per 1000 K), error, z_slope, intercept, reduced chi2, and max non-Tc residual Z.
    """
    tcs, ys, es, els = [], [], [], []
    for el in TC_FIT_ELEMENTS:
        if el not in deltas_xh or el not in errs_xh:
            continue
        tc = TC_LODDERS_K.get(el, np.nan)
        y = deltas_xh[el]
        e = errs_xh[el]
        if np.isfinite(tc) and tc >= min_tc and np.isfinite(y) and np.isfinite(e) and e > 0:
            tcs.append((tc - 1300.0) / 1000.0)  # centered at 1300 K, in units of 1000 K
            ys.append(y)
            es.append(e)
            els.append(el)

    n = len(ys)
    if n < 6:
        return {
            "tc_n": n,
            "tc_slope_per_1000k": np.nan,
            "tc_slope_err": np.nan,
            "tc_z": np.nan,
            "tc_rchi2": np.nan,
            "tc_intercept": np.nan,
        }

    x = np.asarray(tcs, float)
    y = np.asarray(ys, float)
    w = 1.0 / (np.asarray(es, float) ** 2)
    sw = np.sum(w)
    sx = np.sum(w * x)
    sy = np.sum(w * y)
    sxx = np.sum(w * x * x)
    sxy = np.sum(w * x * y)
    det = sw * sxx - sx * sx
    if det <= 1e-12:
        return {"tc_n": n, "tc_slope_per_1000k": np.nan, "tc_slope_err": np.nan, "tc_z": np.nan, "tc_rchi2": np.nan, "tc_intercept": np.nan}

    slope = (sw * sxy - sx * sy) / det
    intercept = (sxx * sy - sx * sxy) / det
    slope_err = np.sqrt(sw / det)
    resid = y - (intercept + slope * x)
    chi2 = float(np.sum(w * resid**2))
    rchi2 = chi2 / max(1, n - 2)
    # Inflate error by sqrt(max(1, rchi2)) so intrinsic scatter doesn't create fake Tc detections
    slope_err_eff = float(slope_err * np.sqrt(max(1.0, rchi2)))
    tc_z = float(slope / max(slope_err_eff, 1e-9))

    return {
        "tc_n": n,
        "tc_slope_per_1000k": float(slope),
        "tc_slope_err": slope_err_eff,
        "tc_z": tc_z,
        "tc_rchi2": float(rchi2),
        "tc_intercept": float(intercept),
    }


def score_chemical_twins(
    twins_df: pd.DataFrame,
    emp_scatter: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute Modes C1 (isolated heavy-element mismatch) & C2 (Tc engulfment vs non-Tc anomaly) for all twins."""
    all_needed = sorted(set(BULK_ELEMENTS + HEAVY_ELEMENTS + ["c", "o", "zn", "k", "cu"]))
    if emp_scatter is None:
        emp_scatter = calibrate_empirical_twin_scatter(twins_df, all_needed)

    rows: list[dict[str, Any]] = []
    for _, r in twins_df.iterrows():
        fe1, fe2 = float(r["fe_h_1"]), float(r["fe_h_2"])
        efe1 = float(r.get("e_fe_h_1", 0.05) or 0.05)
        efe2 = float(r.get("e_fe_h_2", 0.05) or 0.05)
        dfe = fe1 - fe2
        sig_dfe = float(np.sqrt(efe1**2 + efe2**2 + 0.03**2))

        deltas_xfe: dict[str, float] = {}
        errs_xfe: dict[str, float] = {}
        z_xfe: dict[str, float] = {}
        deltas_xh: dict[str, float] = {"fe": dfe}
        errs_xh: dict[str, float] = {"fe": sig_dfe}

        for el in all_needed:
            c1, c2 = f"{el}_fe_1", f"{el}_fe_2"
            e1, e2 = f"e_{el}_fe_1", f"e_{el}_fe_2"
            f1, f2 = f"flag_{el}_fe_1", f"flag_{el}_fe_2"
            if c1 not in r.index or c2 not in r.index:
                continue
            v1, v2 = float(r[c1]), float(r[c2])
            fl1, fl2 = float(r[f1]), float(r[f2])
            if not (np.isfinite(v1) and np.isfinite(v2) and fl1 == 0 and fl2 == 0):
                continue
            er1 = float(r[e1]) if np.isfinite(r[e1]) and r[e1] > 0 else 0.08
            er2 = float(r[e2]) if np.isfinite(r[e2]) and r[e2] > 0 else 0.08
            sig_formal = float(np.hypot(er1, er2))
            # Use max(formal, empirical twin MAD scatter) so rare lines never get artificially huge Z!
            sig_eff = max(sig_formal, emp_scatter.get(el, 0.08))
            d_xfe = v1 - v2
            deltas_xfe[el] = d_xfe
            errs_xfe[el] = sig_eff
            z_xfe[el] = d_xfe / sig_eff

            d_xh = (v1 + fe1) - (v2 + fe2)
            deltas_xh[el] = d_xh
            errs_xh[el] = float(np.hypot(sig_eff, 0.03))

        # Bulk baseline agreement across alpha + iron-peak elements
        bulk_diffs = [deltas_xfe[el] for el in BULK_ELEMENTS if el in deltas_xfe]
        bulk_zs = [abs(z_xfe[el]) for el in BULK_ELEMENTS if el in z_xfe]
        n_bulk = len(bulk_diffs)
        bulk_rms = float(np.sqrt(np.mean(np.square(bulk_diffs)))) if n_bulk else np.nan
        bulk_max_z = float(np.max(bulk_zs)) if n_bulk else np.nan

        # Heavy-element statistics
        heavy_present = [el for el in HEAVY_ELEMENTS if el in z_xfe]
        if heavy_present:
            top_el = max(heavy_present, key=lambda el: abs(z_xfe[el]))
            top_z = float(z_xfe[top_el])
            top_dex = float(deltas_xfe[top_el])
            top_err = float(errs_xfe[top_el])
        else:
            top_el, top_z, top_dex, top_err = "", np.nan, np.nan, np.nan

        # Check AGB s-process mass-transfer signature (coherent >= +0.25 dex jump across >= 3 s-process elements)
        s_vals = [deltas_xfe[el] for el in S_PROCESS_ELEMENTS if el in deltas_xfe]
        n_s_pos = sum(1 for v in s_vals if v >= 0.25)
        n_s_neg = sum(1 for v in s_vals if v <= -0.25)
        n_s_coherent = max(n_s_pos, n_s_neg)
        s_mean_signed = float(np.mean(s_vals)) if s_vals else np.nan

        # Check r-process / fissile / exotic heavy signature
        r_vals = [deltas_xfe[el] for el in R_EXOTIC_ELEMENTS if el in deltas_xfe]
        r_zs = [abs(z_xfe[el]) for el in R_EXOTIC_ELEMENTS if el in z_xfe]
        max_r_z = float(np.max(r_zs)) if r_zs else np.nan

        # Mode C2: Condensation-temperature (Tc) slope fit
        tc = fit_tc_slope(deltas_xh, errs_xh)

        # Classification logic
        bulk_matched = bool(
            (n_bulk >= 5)
            and (abs(dfe) <= 0.10)
            and np.isfinite(bulk_rms)
            and (bulk_rms <= 0.08)
        )
        is_agb_barium = bool(n_s_coherent >= 3 and abs(s_mean_signed) >= 0.22)
        is_planet_engulfment = bool(
            np.isfinite(tc["tc_z"])
            and abs(tc["tc_z"]) >= 3.0
            and abs(tc["tc_slope_per_1000k"]) >= 0.10
            and abs(dfe) >= 0.05
        )
        is_isolated_heavy = bool(
            bulk_matched
            and (not is_agb_barium)
            and np.isfinite(top_z)
            and (abs(top_z) >= 4.5)
            and (abs(top_dex) >= 0.35)
        )

        if is_agb_barium:
            label = "AGB_BA_STAR"
        elif is_isolated_heavy:
            label = "ISOLATED_HEAVY_CAND"
        elif is_planet_engulfment:
            label = "TC_ENGULFMENT"
        elif not bulk_matched and abs(dfe) >= 0.15:
            label = "BULK_MISMATCH"
        else:
            label = "CHEMICALLY_IDENTICAL"

        row: dict[str, Any] = {
            "sobject_id_1": int(r["sobject_id_1"]),
            "sobject_id_2": int(r["sobject_id_2"]),
            "gaia_id_1": int(r["gaia_id_1"]),
            "gaia_id_2": int(r["gaia_id_2"]),
            "ra_1": float(r["ra_1"]),
            "dec_1": float(r["dec_1"]),
            "sep_arcsec": float(r["sep_arcsec"]),
            "sep_au": float(r["sep_au"]),
            "dist_pc": float(r["dist_pc"]),
            "dv_tan_kms": float(r["dv_tan_kms"]),
            "drv_kms": float(r["drv_kms"]),
            "teff_1": float(r["teff_1"]),
            "teff_2": float(r["teff_2"]),
            "dteff": float(r["dteff"]),
            "logg_1": float(r["logg_1"]),
            "logg_2": float(r["logg_2"]),
            "dlogg": float(r["dlogg"]),
            "fe_h_1": fe1,
            "fe_h_2": fe2,
            "dfe_h": dfe,
            "snr_min": min(float(r["snr_1"]), float(r["snr_2"])),
            "ruwe_max": max(float(r["ruwe_1"]), float(r["ruwe_2"])),
            "vsini_max": max(float(r.get("vsini_1", np.nan)), float(r.get("vsini_2", np.nan))),
            "n_bulk": n_bulk,
            "bulk_rms_dex": bulk_rms,
            "bulk_max_z": bulk_max_z,
            "bulk_matched": bulk_matched,
            "n_heavy": len(heavy_present),
            "n_s_coherent": n_s_coherent,
            "s_mean_dex": s_mean_signed,
            "max_r_z": max_r_z,
            "top_heavy_el": top_el,
            "top_heavy_dex": top_dex,
            "top_heavy_err": top_err,
            "top_heavy_z": top_z,
            "abs_top_heavy_z": abs(top_z) if np.isfinite(top_z) else np.nan,
            "tc_n": tc["tc_n"],
            "tc_slope_per_1000k": tc["tc_slope_per_1000k"],
            "tc_slope_err": tc["tc_slope_err"],
            "tc_z": tc["tc_z"],
            "tc_rchi2": tc["tc_rchi2"],
            "c_diff_dex": deltas_xfe.get("c", np.nan),
            "li_diff_dex": (
                float(r["a_li_1"]) - float(r["a_li_2"])
                if ("a_li_1" in r.index and r.get("flag_a_li_1", 1) == 0 and r.get("flag_a_li_2", 1) == 0)
                else np.nan
            ),
            "class_label": label,
        }
        for el in HEAVY_ELEMENTS:
            row[f"d_{el}"] = deltas_xfe.get(el, np.nan)
            row[f"z_{el}"] = z_xfe.get(el, np.nan)
        rows.append(row)

    return pd.DataFrame(rows)


def screen_single_fgk_outliers(fgk_df: pd.DataFrame, min_feh: float = -0.5) -> pd.DataFrame:
    """Mode C3: Screen quiet disk FGK dwarfs for Przybylski-like / extreme heavy-element outliers.

    Detrends each heavy element [X/Fe] against [Fe/H] bins using median & MAD so Galactic chemical
    evolution does not trigger false positives, then flags extreme >= 6-sigma anomalies.
    """
    df = fgk_df[fgk_df["fe_h"] >= min_feh].copy().reset_index(drop=True)
    if len(df) == 0:
        return pd.DataFrame()

    # Bin by [Fe/H] in 0.15 dex bins to detrend Galactic chemical evolution
    bins = np.arange(min_feh, 0.65, 0.15)
    bin_idx = np.digitize(df["fe_h"].to_numpy(float), bins)

    z_cols = []
    for el in HEAVY_ELEMENTS:
        vc, ec, fc = f"{el}_fe", f"e_{el}_fe", f"flag_{el}_fe"
        if vc not in df.columns:
            continue
        vals = df[vc].to_numpy(float)
        errs = df[ec].to_numpy(float)
        flags = df[fc].to_numpy(float)
        ok = np.isfinite(vals) & (flags == 0)
        z_arr = np.full(len(df), np.nan, dtype=float)
        ex_arr = np.full(len(df), np.nan, dtype=float)

        for b in np.unique(bin_idx):
            m = ok & (bin_idx == b)
            if int(m.sum()) < 30:
                continue
            med = float(np.median(vals[m]))
            mad = max(1.4826 * float(np.median(np.abs(vals[m] - med))), 0.04)
            sig = np.maximum(np.where(np.isfinite(errs[m]) & (errs[m] > 0), errs[m], mad), mad)
            ex_arr[m] = vals[m] - med
            z_arr[m] = (vals[m] - med) / sig

        df[f"ex_{el}"] = ex_arr
        df[f"z_{el}"] = z_arr
        z_cols.append(f"z_{el}")

    z_mat = df[z_cols].to_numpy(float)
    with np.errstate(all="ignore"):
        df["n_heavy_clean"] = np.sum(np.isfinite(z_mat), axis=1)
        df["n_heavy_z5"] = np.sum(z_mat >= 5.0, axis=1)
        df["n_heavy_z7"] = np.sum(z_mat >= 7.0, axis=1)
        df["max_heavy_z"] = np.nanmax(z_mat, axis=1)
        # Count s-process vs r/exotic enhancements (>= +0.5 dex and Z >= 5)
        s_mat = np.column_stack([df[f"ex_{el}"].to_numpy(float) for el in S_PROCESS_ELEMENTS if f"ex_{el}" in df.columns])
        s_z = np.column_stack([df[f"z_{el}"].to_numpy(float) for el in S_PROCESS_ELEMENTS if f"z_{el}" in df.columns])
        r_mat = np.column_stack([df[f"ex_{el}"].to_numpy(float) for el in R_EXOTIC_ELEMENTS if f"ex_{el}" in df.columns])
        r_z = np.column_stack([df[f"z_{el}"].to_numpy(float) for el in R_EXOTIC_ELEMENTS if f"z_{el}" in df.columns])
        df["n_s_rich"] = np.sum((s_mat >= 0.45) & (s_z >= 5.0), axis=1)
        df["n_r_exotic_rich"] = np.sum((r_mat >= 0.45) & (r_z >= 5.0), axis=1)

    # Identify top element name per star
    top_names = []
    for row_z in z_mat:
        if np.all(~np.isfinite(row_z)):
            top_names.append("")
        else:
            j = int(np.nanargmax(row_z))
            top_names.append(z_cols[j][2:])
    df["top_el"] = top_names
    return df
