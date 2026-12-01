"""Physical 6D co-moving wide binary matcher with empirical RA-shifted chance-alignment calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

K_PM = 4.74047  # km/s per (mas/yr) / mas


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def deduplicate_stars(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-SNR GALAH observation per unique Gaia DR3 source_id."""
    out = df.dropna(subset=["gaiadr3_source_id", "ra", "dec", "parallax", "pmra", "pmdec"]).copy()
    if "snr_px_ccd3" in out.columns:
        out = out.sort_values("snr_px_ccd3", ascending=False)
    return out.drop_duplicates(subset=["gaiadr3_source_id"], keep="first").reset_index(drop=True)


def _eval_candidate_pairs(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    idx1: np.ndarray,
    idx2: np.ndarray,
    min_sep_arcsec: float = 2.0,
    max_sep_au: float = 50_000.0,
    max_plx_sigma: float = 3.0,
    max_dv_tan_kms: float = 5.0,
    max_drv_kms: float = 5.0,
    mtot_msun: float = 2.5,
) -> pd.DataFrame:
    if len(idx1) == 0:
        return pd.DataFrame()

    ra1 = df1["ra"].to_numpy(float)[idx1]
    dec1 = df1["dec"].to_numpy(float)[idx1]
    ra2 = df2["ra"].to_numpy(float)[idx2]
    dec2 = df2["dec"].to_numpy(float)[idx2]

    # Exact Haversine angular separation (arcsec)
    dra = np.deg2rad(ra2 - ra1)
    ddec = np.deg2rad(dec2 - dec1)
    a = np.sin(0.5 * ddec) ** 2 + np.cos(np.deg2rad(dec1)) * np.cos(np.deg2rad(dec2)) * np.sin(0.5 * dra) ** 2
    sep_arcsec = np.rad2deg(2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))) * 3600.0

    plx1 = df1["parallax"].to_numpy(float)[idx1]
    eplx1 = df1["parallax_error"].to_numpy(float)[idx1]
    plx2 = df2["parallax"].to_numpy(float)[idx2]
    eplx2 = df2["parallax_error"].to_numpy(float)[idx2]

    # Inverse-variance weighted mean parallax
    w1 = 1.0 / np.maximum(eplx1**2, 1e-8)
    w2 = 1.0 / np.maximum(eplx2**2, 1e-8)
    plx_mean = (w1 * plx1 + w2 * plx2) / (w1 + w2)
    plx_sig = np.abs(plx1 - plx2) / np.sqrt(eplx1**2 + eplx2**2)

    # Projected physical separation (AU)
    dist_pc = 1000.0 / np.maximum(plx_mean, 1e-4)
    sep_au = sep_arcsec * dist_pc

    # Tangential velocity difference (km/s) vs Keplerian escape bound
    pmra1 = df1["pmra"].to_numpy(float)[idx1]
    pmdec1 = df1["pmdec"].to_numpy(float)[idx1]
    epmra1 = df1["pmra_error"].to_numpy(float)[idx1]
    epmdec1 = df1["pmdec_error"].to_numpy(float)[idx1]

    pmra2 = df2["pmra"].to_numpy(float)[idx2]
    pmdec2 = df2["pmdec"].to_numpy(float)[idx2]
    epmra2 = df2["pmra_error"].to_numpy(float)[idx2]
    epmdec2 = df2["pmdec_error"].to_numpy(float)[idx2]

    dpmra = pmra1 - pmra2
    dpmdec = pmdec1 - pmdec2
    dpm = np.hypot(dpmra, dpmdec)
    sig_dpmra2 = epmra1**2 + epmra2**2
    sig_dpmdec2 = epmdec1**2 + epmdec2**2
    # Uncertainty along the dpm vector
    sig_dpm = np.sqrt(
        (dpmra**2 * sig_dpmra2 + dpmdec**2 * sig_dpmdec2) / np.maximum(dpm**2, 1e-12)
    )
    dv_tan = K_PM * dpm / np.maximum(plx_mean, 1e-4)
    sig_dv_tan = K_PM * sig_dpm / np.maximum(plx_mean, 1e-4)

    # Escape velocity bound: v_esc = sqrt(2 G M_tot / s_perp) = 1.331 * sqrt(M_tot / (s_AU / 1000)) km/s
    v_orb_max = 1.331 * np.sqrt(mtot_msun / np.maximum(sep_au / 1000.0, 0.01))

    # Radial velocity consistency (using GALAH rv_comp_1; guard against huge sentinel errors)
    rv1 = df1["rv_comp_1"].to_numpy(float)[idx1]
    erv1_raw = df1["e_rv_comp_1"].to_numpy(float)[idx1]
    erv1 = np.where(np.isfinite(erv1_raw) & (erv1_raw >= 0) & (erv1_raw <= 5.0), erv1_raw, 0.5)
    rv2 = df2["rv_comp_1"].to_numpy(float)[idx2]
    erv2_raw = df2["e_rv_comp_1"].to_numpy(float)[idx2]
    erv2 = np.where(np.isfinite(erv2_raw) & (erv2_raw >= 0) & (erv2_raw <= 5.0), erv2_raw, 0.5)
    drv = np.abs(rv1 - rv2)
    sig_drv = np.sqrt(erv1**2 + erv2**2 + 0.3**2)  # 0.3 km/s zero-point floor

    # For very wide conatal pairs (50k-200k AU), enforce tighter 3D co-moving bound (< 2.0 km/s)
    dv_cap = np.where(sep_au <= 50_000.0, max_dv_tan_kms, 2.0)
    drv_cap = np.where(sep_au <= 50_000.0, max_drv_kms, 2.0)

    keep = (
        (sep_arcsec >= min_sep_arcsec)
        & (sep_au <= max_sep_au)
        & (plx_sig <= max_plx_sigma)
        & (dv_tan <= v_orb_max + 3.0 * sig_dv_tan + 0.35)
        & (dv_tan <= dv_cap)
        & np.isfinite(drv)
        & (drv <= np.minimum(drv_cap, v_orb_max + 3.0 * sig_drv + 0.5))
    )
    if not np.any(keep):
        return pd.DataFrame()

    i1 = idx1[keep]
    i2 = idx2[keep]
    # Order primary (1) as the brighter star (lower phot_g_mean_mag)
    g1 = df1["phot_g_mean_mag"].to_numpy(float)[i1]
    g2 = df2["phot_g_mean_mag"].to_numpy(float)[i2]
    swap = g2 < g1
    # Only swap when matching within the same dataframe (df1 is df2)
    if df1 is df2:
        p1 = np.where(swap, i2, i1)
        p2 = np.where(swap, i1, i2)
    else:
        p1, p2 = i1, i2

    out = pd.DataFrame(
        {
            "sobject_id_1": df1["sobject_id"].to_numpy(np.int64)[p1],
            "sobject_id_2": df2["sobject_id"].to_numpy(np.int64)[p2],
            "gaia_id_1": df1["gaiadr3_source_id"].to_numpy(np.int64)[p1],
            "gaia_id_2": df2["gaiadr3_source_id"].to_numpy(np.int64)[p2],
            "ra_1": df1["ra"].to_numpy(float)[p1],
            "dec_1": df1["dec"].to_numpy(float)[p1],
            "ra_2": df2["ra"].to_numpy(float)[p2],
            "dec_2": df2["dec"].to_numpy(float)[p2],
            "sep_arcsec": sep_arcsec[keep],
            "sep_au": sep_au[keep],
            "dist_pc": dist_pc[keep],
            "plx_sig": plx_sig[keep],
            "dv_tan_kms": dv_tan[keep],
            "sig_dv_tan_kms": sig_dv_tan[keep],
            "v_orb_max_kms": v_orb_max[keep],
            "drv_kms": drv[keep],
            "sig_drv_kms": sig_drv[keep],
            "teff_1": df1["teff"].to_numpy(float)[p1],
            "teff_2": df2["teff"].to_numpy(float)[p2],
            "logg_1": df1["logg"].to_numpy(float)[p1],
            "logg_2": df2["logg"].to_numpy(float)[p2],
            "fe_h_1": df1["fe_h"].to_numpy(float)[p1],
            "fe_h_2": df2["fe_h"].to_numpy(float)[p2],
            "snr_1": df1["snr_px_ccd3"].to_numpy(float)[p1],
            "snr_2": df2["snr_px_ccd3"].to_numpy(float)[p2],
            "ruwe_1": df1["ruwe"].to_numpy(float)[p1],
            "ruwe_2": df2["ruwe"].to_numpy(float)[p2],
            "flag_sp_1": df1["flag_sp"].to_numpy(int)[p1],
            "flag_sp_2": df2["flag_sp"].to_numpy(int)[p2],
        }
    )
    out["dteff"] = np.abs(out["teff_1"] - out["teff_2"])
    out["dlogg"] = np.abs(out["logg_1"] - out["logg_2"])
    out["dfeh"] = out["fe_h_1"] - out["fe_h_2"]
    return out.sort_values("sep_au").reset_index(drop=True)


def _query_stratified_pairs(
    cat1: pd.DataFrame,
    cat2: pd.DataFrame,
    same_cat: bool,
    max_sep_au: float,
    max_ang_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance-stratified spherical cKDTree search so distant stars only search tiny angular radii."""
    # Parallax bins (mas): (lo, hi). Overlap lower bound by 0.7x so boundary parallax pairs are never missed.
    shells = [(0.3, 1.5), (1.5, 4.0), (4.0, 12.0), (12.0, 35.0), (35.0, 1e6)]
    xyz1 = _radec_to_xyz(cat1["ra"].to_numpy(float), cat1["dec"].to_numpy(float))
    xyz2 = xyz1 if same_cat else _radec_to_xyz(cat2["ra"].to_numpy(float), cat2["dec"].to_numpy(float))
    plx1 = cat1["parallax"].to_numpy(float)
    plx2 = plx1 if same_cat else cat2["parallax"].to_numpy(float)

    seen_i1: list[np.ndarray] = []
    seen_i2: list[np.ndarray] = []

    for plo, phi in shells:
        m1 = (plx1 >= plo) & (plx1 < phi)
        if not np.any(m1):
            continue
        # Companion can have slightly lower or higher parallax within 3-sigma -> pad shell bounds generously
        m2 = (plx2 >= plo * 0.65) & (plx2 <= phi * 1.45)
        if not np.any(m2):
            continue
        idx1 = np.flatnonzero(m1)
        idx2 = np.flatnonzero(m2)
        # Max angular radius for this shell's nearest star (plx = min(phi, max(plx1[m1])))
        plx_near = float(np.max(plx1[m1]))
        ang_deg = min(max_ang_deg, (max_sep_au / (1000.0 / max(plx_near, 0.1))) / 3600.0 * 1.15)
        chord = 2.0 * np.sin(0.5 * np.deg2rad(ang_deg))

        t1 = cKDTree(xyz1[idx1])
        t2 = cKDTree(xyz2[idx2])
        res = t1.query_ball_tree(t2, r=chord)
        # Vectorized flattening
        lens = np.fromiter((len(x) for x in res), dtype=np.int64, count=len(res))
        total = int(lens.sum())
        if total == 0:
            continue
        loc1 = np.repeat(idx1, lens)
        flat_j = np.fromiter((j for sub in res for j in sub), dtype=np.int64, count=total)
        loc2 = idx2[flat_j]
        if same_cat:
            keep = loc1 < loc2
        else:
            keep = loc1 != loc2
        if np.any(keep):
            seen_i1.append(loc1[keep])
            seen_i2.append(loc2[keep])

    if not seen_i1:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    all1 = np.concatenate(seen_i1)
    all2 = np.concatenate(seen_i2)
    # Deduplicate overlapping shell hits
    keys = all1.astype(np.int64) * np.int64(len(cat2) + 1) + all2.astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    return all1[uniq], all2[uniq]


def find_wide_binaries(
    df: pd.DataFrame,
    min_sep_arcsec: float = 2.0,
    max_sep_au: float = 50_000.0,
    max_ang_deg: float = 1.0,
    max_plx_sigma: float = 3.0,
    max_dv_tan_kms: float = 5.0,
    max_drv_kms: float = 5.0,
) -> pd.DataFrame:
    """Find physical 6D co-moving wide binaries within a deduplicated GALAH DR4 catalog."""
    cat = deduplicate_stars(df)
    i1, i2 = _query_stratified_pairs(cat, cat, same_cat=True, max_sep_au=max_sep_au, max_ang_deg=max_ang_deg)
    if len(i1) == 0:
        return pd.DataFrame()
    return _eval_candidate_pairs(
        cat,
        cat,
        i1,
        i2,
        min_sep_arcsec=min_sep_arcsec,
        max_sep_au=max_sep_au,
        max_plx_sigma=max_plx_sigma,
        max_dv_tan_kms=max_dv_tan_kms,
        max_drv_kms=max_drv_kms,
    )


def run_ra_shifted_null(
    df: pd.DataFrame,
    ra_shift_deg: float = 1.5,
    min_sep_arcsec: float = 2.0,
    max_sep_au: float = 50_000.0,
    max_ang_deg: float = 1.0,
    max_plx_sigma: float = 3.0,
    max_dv_tan_kms: float = 5.0,
    max_drv_kms: float = 5.0,
) -> pd.DataFrame:
    """Empirical chance-alignment null: shift RA by +1.5 deg and cross-match with identical 6D cuts."""
    cat1 = deduplicate_stars(df)
    cat2 = cat1.copy()
    cat2["ra"] = (cat2["ra"].to_numpy(float) + ra_shift_deg) % 360.0
    i1, i2 = _query_stratified_pairs(cat1, cat2, same_cat=False, max_sep_au=max_sep_au, max_ang_deg=max_ang_deg)
    if len(i1) == 0:
        return pd.DataFrame()
    return _eval_candidate_pairs(
        cat1,
        cat2,
        i1,
        i2,
        min_sep_arcsec=min_sep_arcsec,
        max_sep_au=max_sep_au,
        max_plx_sigma=max_plx_sigma,
        max_dv_tan_kms=max_dv_tan_kms,
        max_drv_kms=max_drv_kms,
    )
