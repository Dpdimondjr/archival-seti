"""SDSS APOGEE DR17 Near-IR (1.51–1.70 um, R=22,500) laser technosignature search engine."""

from __future__ import annotations

import io
import re
from typing import Any
import warnings

import numpy as np
import pandas as pd
import requests
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.optimize import curve_fit

from lasertomo.residuals import C_KMS, lsf_kernel
from lasertomo.tomography import eirp_to_tx_power_w, line_flux_to_eirp_w

SDSS_SKYSERVER_SQL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
SDSS_APOGEE_SAS = "https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/stars"

# APOGEE DR17 uniform log10-wavelength grid (vacuum barycentric Angstroms)
APOGEE_CRVAL1 = 4.179
APOGEE_CDELT1 = 6.0e-6
APOGEE_NPIX = 8575
APOGEE_DV_KMS = C_KMS * np.log(10.0) * APOGEE_CDELT1  # 4.14468 km/s per pixel
APOGEE_SPEC_RES = 22500.0
APOGEE_SIGMA_LSF_PX = (C_KMS / APOGEE_SPEC_RES) / (2.354820045 * APOGEE_DV_KMS)  # 1.365 px

# APOGEE_PIXMASK bits to exclude:
# 0=BADPIX, 1=CRPIX, 2=SATPIX, 3=UNFIXABLE, 4=BADDARK, 5=BADFLAT, 6=BADERR,
# 7=NOSKY, 9=PERSIST_HIGH, 10=PERSIST_MED, 12=SIG_SKYLINE, 13=SIG_TELLURIC, 14=NOT_ENOUGH_PSF
APOGEE_BAD_MASK = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)
    | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 14)
)

_VISIT_RE = re.compile(r"(?:ap|as)Visit-dr17-([^-]+)-(\d+)-(\d+)")


def apogee_wave_grid(n_pix: int = APOGEE_NPIX, crval1: float = APOGEE_CRVAL1, cdelt1: float = APOGEE_CDELT1) -> np.ndarray:
    """Return vacuum barycentric wavelength array in Angstroms."""
    return 10.0 ** (crval1 + cdelt1 * np.arange(n_pix, dtype=np.float64))


def query_apogee_targets(
    min_parallax_mas: float = 5.0,
    min_visits: int = 3,
    min_snr: float = 50.0,
    limit: int | None = None,
    timeout: int = 180,
) -> pd.DataFrame:
    """Query SDSS DR17 SkyServer for nearby, high-SNR, multi-visit APOGEE stars."""
    top_clause = f"TOP {int(limit)}" if limit is not None else ""
    sql = f"""
    SELECT {top_clause}
        apogee_id, telescope, field, ra, dec, snr, nvisits,
        rv_teff, rv_logg, vhelio_avg, starflag,
        gaiaedr3_parallax, gaiaedr3_parallax_error
    FROM apogeeStar
    WHERE nvisits >= {int(min_visits)}
      AND snr >= {float(min_snr)}
      AND gaiaedr3_parallax >= {float(min_parallax_mas)}
      AND gaiaedr3_parallax_error > 0
      AND (gaiaedr3_parallax / gaiaedr3_parallax_error) >= 10
    ORDER BY gaiaedr3_parallax DESC
    """
    resp = requests.get(SDSS_SKYSERVER_SQL, params={"cmd": sql, "format": "csv"}, timeout=timeout)
    resp.raise_for_status()
    lines = [ln for ln in resp.text.splitlines() if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df["dist_pc"] = 1000.0 / df["gaiaedr3_parallax"].astype(float)
    return df


def fetch_apstar(telescope: str, field: str, apogee_id: str, timeout: int = 45) -> dict[str, Any]:
    """Stream one DR17 apStar/asStar FITS file into memory and extract visit arrays + metadata."""
    from astropy.io import fits

    tel = str(telescope).strip()
    fld = str(field).strip()
    aid = str(apogee_id).strip()
    prefix = "asStar" if tel == "lco25m" else "apStar"
    url = f"{SDSS_APOGEE_SAS}/{tel}/{fld}/{prefix}-dr17-{aid}.fits"

    last_err: Exception | None = None
    for _ in range(3):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            with fits.open(io.BytesIO(resp.content)) as hdul:
                h0 = hdul[0].header
                h1 = hdul[1].header
                fl = np.asarray(hdul[1].data, dtype=np.float32)
                er = np.asarray(hdul[2].data, dtype=np.float32)
                mk = np.asarray(hdul[3].data, dtype=np.int64)
                sk = np.asarray(hdul[4].data, dtype=np.float32)
                ske = np.asarray(hdul[5].data, dtype=np.float32)
                tl = np.asarray(hdul[6].data, dtype=np.float32)

                # Rows 0,1 are combined; rows 2: are individual visits (if 2D)
                if fl.ndim == 1:
                    raise RuntimeError("Single-row apStar (no multi-visit breakdown)")
                n_vis = fl.shape[0] - 2
                if n_vis < 2:
                    raise RuntimeError(f"Only {n_vis} visits in apStar")

                v_flux = fl[2:]
                v_err = er[2:]
                v_mask = mk[2:]
                v_sky = sk[2:] if sk.shape[0] == fl.shape[0] else np.zeros_like(v_flux)
                v_skye = ske[2:] if ske.shape[0] == fl.shape[0] else np.ones_like(v_flux)
                v_tell = tl[2:] if tl.shape[0] == fl.shape[0] else np.ones_like(v_flux)

                wave = apogee_wave_grid(
                    n_pix=fl.shape[1],
                    crval1=float(h1.get("CRVAL1", APOGEE_CRVAL1)),
                    cdelt1=float(h1.get("CDELT1", APOGEE_CDELT1)),
                )

                # Parse per-visit metadata from HDU 9
                visits_meta: list[dict[str, Any]] = []
                if len(hdul) > 9 and hdul[9].data is not None:
                    vt = hdul[9].data
                    for i in range(min(n_vis, len(vt))):
                        fn = str(vt["filename"][i]).strip()
                        m = _VISIT_RE.search(fn)
                        plate = m.group(1) if m else ""
                        mjd = int(m.group(2)) if m else -1
                        fiber = int(m.group(3)) if m else -1
                        visits_meta.append(
                            {
                                "visit_idx": i,
                                "filename": fn,
                                "plate": plate,
                                "mjd": mjd,
                                "fiber": fiber,
                                "jd": float(vt["jd"][i]),
                                "bc_kms": float(vt["bc"][i]),
                                "vhelio_kms": float(vt["vhelio"][i]),
                                "snr": float(vt["snr"][i]),
                            }
                        )
                while len(visits_meta) < n_vis:
                    visits_meta.append(
                        {
                            "visit_idx": len(visits_meta),
                            "filename": "",
                            "plate": "",
                            "mjd": -1,
                            "fiber": -1,
                            "jd": np.nan,
                            "bc_kms": 0.0,
                            "vhelio_kms": float(h0.get("VHELIO", 0.0)),
                            "snr": np.nan,
                        }
                    )

                return {
                    "apogee_id": aid,
                    "telescope": tel,
                    "field": fld,
                    "vhelio_avg": float(h0.get("VHELIO", 0.0)),
                    "wave": wave,
                    "v_flux": v_flux,      # 10^-17 erg/s/cm^2/A
                    "v_err": v_err,
                    "v_mask": v_mask,
                    "v_sky": v_sky,
                    "v_sky_err": v_skye,
                    "v_tell": v_tell,
                    "visits": visits_meta,
                }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _fit_lsf(seg: np.ndarray, seg_err: np.ndarray, sigma_lsf: float = APOGEE_SIGMA_LSF_PX) -> tuple[float, float, float]:
    half = len(seg) // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    scale = float(np.max(np.abs(seg[max(0, half - 3) : min(len(seg), half + 4)])))
    if not np.isfinite(scale) or scale <= 0:
        return np.nan, np.nan, np.nan
    y = seg / scale
    e = seg_err / scale
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() < 7:
        return np.nan, np.nan, np.nan
    try:
        popt, _ = curve_fit(
            lambda xx, a, x0, s, c: a * np.exp(-0.5 * ((xx - x0) / s) ** 2) + c,
            x[ok],
            y[ok],
            p0=[max(0.1, float(y[half])), 0.0, sigma_lsf, 0.0],
            sigma=e[ok],
            absolute_sigma=True,
            bounds=([0.0, -2.0, 0.3, -5.0], [5.0, 2.0, 8.0, 5.0]),
            maxfev=2000,
        )
        sig = float(popt[2])
        fwhm_kms = sig * 2.354820045 * APOGEE_DV_KMS
        mod = popt[0] * np.exp(-0.5 * ((x - popt[1]) / popt[2]) ** 2) + popt[3]
        rchi2 = float(np.sum(((y[ok] - mod[ok]) / e[ok]) ** 2) / max(1, ok.sum() - 4))
        return sig, fwhm_kms, rchi2
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, np.nan


def analyze_apstar(
    star: dict[str, Any],
    dist_pc: float,
    z_static_thresh: float = 10.0,
    z_diff_thresh: float = 10.0,
    max_per_mode: int = 10,
) -> tuple[list[dict], list[dict]]:
    """Run BOTH persistent multi-visit (Mode 1) and differential variable/orbiting (Mode 2) near-IR laser searches.

    Returns (static_candidates, diff_candidates).
    """
    wave = star["wave"]
    v_flux = star["v_flux"].astype(np.float64)
    v_err = star["v_err"].astype(np.float64)
    v_mask = star["v_mask"]
    v_sky = star["v_sky"].astype(np.float64)
    v_skye = star["v_sky_err"].astype(np.float64)
    v_tell = star["v_tell"].astype(np.float64)
    visits = star["visits"]
    vhelio = float(star["vhelio_avg"]) if np.isfinite(star["vhelio_avg"]) else 0.0

    n_vis, n_pix = v_flux.shape
    if n_vis < 3:
        return [], []

    # Good pixel mask: no APOGEE bad/CR/persist/sky/telluric bits, positive finite flux & err, clean telluric transmission
    good = (
        ((v_mask & APOGEE_BAD_MASK) == 0)
        & np.isfinite(v_flux)
        & np.isfinite(v_err)
        & (v_err > 0)
        & (v_flux > 0)
        & (v_tell > 0.70)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        # Normalize per-visit smooth throughput variations (151 px = 625 km/s >> 3.2 px LSF)
        f_nan = np.where(good, v_flux, np.nan)
        ep_med = np.nanmedian(f_nan, axis=1)
        pos_ep = ep_med[np.isfinite(ep_med) & (ep_med > 0)]
        if len(pos_ep) < 3:
            return [], []
        med_all = float(np.median(pos_ep))
        c_scale = np.where(np.isfinite(ep_med) & (ep_med > 0), ep_med / med_all, 1.0)
        f_c = f_nan / c_scale[:, None]
        m0 = np.nanmedian(f_c, axis=0)

        scale = np.repeat(c_scale[:, None], n_pix, axis=1)
        pos_m0 = np.isfinite(m0) & (m0 > 0)
        for i in range(n_vis):
            ok = good[i] & pos_m0 & (f_c[i] > 0)
            ratio = np.where(ok, np.clip(f_c[i] / np.maximum(m0, 1e-30), 0.2, 5.0), 1.0)
            r_sm = uniform_filter1d(median_filter(ratio, size=51, mode="nearest"), size=151, mode="nearest")
            scale[i] = c_scale[i] * np.clip(r_sm, 0.2, 5.0)

        f_norm = np.where(good, v_flux / scale, np.nan)
        e_norm = np.where(good, v_err / scale, np.nan)

        # Master median spectrum across visits
        n_good_pix = np.sum(good, axis=0)
        master = np.nanmedian(f_norm, axis=0)
        master_e = np.nanmedian(e_norm, axis=0) / np.sqrt(np.maximum(n_good_pix, 1))
        resid = f_norm - master[None, :]

        # Empirical per-pixel error across visits (guards against unflagged variable tellurics/sky)
        emp_sig = 1.4826 * np.nanmedian(np.abs(resid), axis=0)
        emp_sig = np.where(np.isfinite(emp_sig) & (n_good_pix >= 3), emp_sig, np.inf)

    kern, kern_sum = lsf_kernel(APOGEE_SIGMA_LSF_PX, half_width=5)
    kern2 = kern * kern
    pad = 20

    # --- MODE 1: Persistent Multi-Visit Static Barycentric Near-IR Laser Search ---
    static_cands: list[dict] = []
    ok_m = np.isfinite(master) & np.isfinite(master_e) & (master_e > 0) & (n_good_pix >= 3)
    if ok_m.sum() > 1000:
        m_fill = np.where(ok_m, master, 0.0)
        baseline = median_filter(m_fill, size=31, mode="nearest")
        excess = np.where(ok_m, master - baseline, 0.0)
        loc_mad = 1.4826 * median_filter(np.abs(excess), size=151, mode="nearest")
        eff_em = np.maximum(master_e, loc_mad)
        wm = np.where(ok_m & (eff_em > 0), 1.0 / (eff_em**2), 0.0)

        num_m = np.convolve(wm * excess, kern, mode="same")
        den_m = np.convolve(wm, kern2, mode="same")
        zm = np.where(den_m > 0, num_m / np.sqrt(np.maximum(den_m, 1e-30)), 0.0)
        zm[:pad] = 0.0
        zm[-pad:] = 0.0

        hits = np.flatnonzero(zm >= z_static_thresh)
        peaks = [(float(zm[p]), int(p)) for p in hits if zm[p] >= zm[p - 1] and zm[p] >= zm[p + 1]]
        peaks.sort(reverse=True)
        kept_m: list[tuple[float, int]] = []
        for val, p0 in peaks:
            if all(abs(p0 - pk) > 15 for _, pk in kept_m):
                kept_m.append((val, p0))
                if len(kept_m) >= max_per_mode:
                    break

        half = 10
        for z_val, p0 in kept_m:
            # Check clean unmasked core across visits and persistence across >= 3 separate visits
            core_good = np.all(good[:, p0 - 2 : p0 + 3], axis=1)
            n_vis_clean = int(core_good.sum())
            if n_vis_clean < 3:
                continue
            # Per-visit excess above local baseline
            vis_z = []
            sky_z_list = []
            for i in np.flatnonzero(core_good):
                loc_b = float(np.nanmedian(f_norm[i, max(0, p0 - 15) : min(n_pix, p0 + 16)]))
                vz = float((f_norm[i, p0] - loc_b) / max(e_norm[i, p0], 1e-30))
                vis_z.append(vz)
                # Sky spike check in HDU 4
                sk_seg = v_sky[i, max(0, p0 - 15) : min(n_pix, p0 + 16)]
                sk_med = float(np.nanmedian(sk_seg))
                sk_mad = float(1.4826 * np.nanmedian(np.abs(sk_seg - sk_med)))
                sz = float((v_sky[i, p0] - sk_med) / max(sk_mad, v_skye[i, p0], 1e-12))
                sky_z_list.append(sz)

            n_vis_pos = int(sum(z > 3.0 for z in vis_z))
            med_sky_z = float(np.median(sky_z_list)) if sky_z_list else 0.0
            max_sky_z = float(np.max(sky_z_list)) if sky_z_list else 0.0

            seg = excess[p0 - half : p0 + half + 1]
            seg_e = eff_em[p0 - half : p0 + half + 1]
            sig_px, fwhm_kms, rchi2 = _fit_lsf(seg, seg_e)
            nb_ratio = (0.5 * (seg[half - 1] + seg[half + 1]) / seg[half]) if seg[half] > 0 else 0.0

            # Must sit strictly above surrounding continuum AND have real emission contrast & sharpness
            # (kills 1-6% inter-line continuum bumps between molecular bands in cool dwarfs/giants)
            win = master[max(0, p0 - 50) : min(n_pix, p0 + 51)]
            win_ok = win[np.isfinite(win)]
            above_cont = bool(len(win_ok) > 10 and master[p0] > np.percentile(win_ok, 92) + 3.0 * eff_em[p0])

            loc_bg30 = float(np.nanmedian(master[max(0, p0 - 30) : min(n_pix, p0 + 31)]))
            loc_p90_40 = float(np.nanpercentile(master[max(0, p0 - 40) : min(n_pix, p0 + 41)], 90))
            wings3 = float(0.5 * (master[max(0, p0 - 3)] + master[min(n_pix - 1, p0 + 3)]))
            contrast_pct = 100.0 * (float(master[p0]) - loc_bg30) / max(loc_bg30, 1e-12)
            above_p90_pct = 100.0 * (float(master[p0]) - loc_p90_40) / max(loc_p90_40, 1e-12)
            sharp_pct = 100.0 * (float(master[p0]) - wings3) / max(wings3, 1e-12)
            mask_or = int(np.bitwise_or.reduce(v_mask[core_good, p0]))
            n_unique_fibers = len({int(visits[i]["fiber"]) for i in np.flatnonzero(core_good) if int(visits[i]["fiber"]) > 0})

            # NOTE: APOGEE apStar WAVE is already shifted into the STELLAR REST FRAME!
            w_rest = float(wave[p0])
            w_bary = w_rest * (1.0 + vhelio / C_KMS)
            med_bc = float(np.nanmedian([v["bc_kms"] for v in visits]))
            w_topo = w_rest * (1.0 + (vhelio - med_bc) / C_KMS)

            # Flux calibration: apStar FLUX is in 10^-17 erg/s/cm^2/A
            dlam_px = w_rest * (APOGEE_DV_KMS / C_KMS)
            peak_flam_cgs = float(num_m[p0] / den_m[p0]) * 1e-17
            line_flux_cgs = peak_flam_cgs * dlam_px * kern_sum
            eirp_w = float(line_flux_to_eirp_w(line_flux_cgs, dist_pc))
            tx10m_w = float(eirp_to_tx_power_w(eirp_w, w_rest, dish_m=10.0))

            lsf_ok = bool(
                np.isfinite(sig_px)
                and (0.55 * APOGEE_SIGMA_LSF_PX <= sig_px <= 2.0 * APOGEE_SIGMA_LSF_PX)
                and (0.40 <= nb_ratio <= 1.15)
            )
            persist_ok = bool(n_vis_pos >= max(3, int(np.ceil(0.6 * n_vis_clean))))
            sky_ok = bool(med_sky_z < 5.0)
            contrast_ok = bool(contrast_pct >= 6.0 and above_p90_pct >= 4.0 and sharp_pct >= 4.0)
            vet_pass = bool(lsf_ok and persist_ok and above_cont and sky_ok and contrast_ok)

            static_cands.append(
                {
                    "apogee_id": star["apogee_id"],
                    "telescope": star["telescope"],
                    "field": star["field"],
                    "dist_pc": dist_pc,
                    "n_visits": n_vis,
                    "n_vis_clean": n_vis_clean,
                    "n_vis_pos3": n_vis_pos,
                    "n_unique_fibers": n_unique_fibers,
                    "p0": p0,
                    "wave_rest_A": w_rest,
                    "wave_bary_A": w_bary,
                    "wave_topo_med_A": w_topo,
                    "z_static": z_val,
                    "contrast_pct": contrast_pct,
                    "above_p90_pct": above_p90_pct,
                    "sharp_pct": sharp_pct,
                    "mask_or": mask_or,
                    "nb_ratio": float(nb_ratio),
                    "fit_fwhm_kms": fwhm_kms,
                    "fit_rchi2": rchi2,
                    "med_sky_z": med_sky_z,
                    "max_sky_z": max_sky_z,
                    "eirp_w": eirp_w,
                    "tx10m_w": tx10m_w,
                    "above_cont": above_cont,
                    "contrast_ok": contrast_ok,
                    "lsf_ok": lsf_ok,
                    "persist_ok": persist_ok,
                    "sky_ok": sky_ok,
                    "vet_pass": vet_pass,
                }
            )

    # --- MODE 2: Differential Variable / Orbiting / Intermittent Near-IR Laser Search ---
    diff_cands: list[dict] = []
    eff_ed = np.maximum(e_norm, emp_sig[None, :])
    valid_d = good & np.isfinite(resid) & np.isfinite(eff_ed) & (eff_ed > 0) & (n_good_pix[None, :] >= 3)
    wd = np.where(valid_d, 1.0 / (eff_ed**2), 0.0)
    rd = np.where(valid_d, resid, 0.0)

    raw_dhits: list[tuple[float, int, int, float]] = []
    for i in range(n_vis):
        num = np.convolve(wd[i] * rd[i], kern, mode="same")
        den = np.convolve(wd[i], kern2, mode="same")
        zd = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
        zd[:pad] = 0.0
        zd[-pad:] = 0.0
        idx = np.flatnonzero(zd >= z_diff_thresh)
        for p in idx:
            val = float(zd[p])
            if val >= zd[p - 1] and val >= zd[p + 1]:
                raw_dhits.append((val, i, int(p), float(num[p] / den[p])))

    raw_dhits.sort(reverse=True)
    kept_d: list[tuple[float, int, int, float]] = []
    for item in raw_dhits:
        _, vi, p0, _ = item
        if all((vi != k[1]) or (abs(p0 - k[2]) > 15) for k in kept_d):
            kept_d.append(item)
            if len(kept_d) >= max_per_mode:
                break

    half = 10
    for z_val, vi, p0, peak_flam_17 in kept_d:
        # Strict mask hygiene across the entire +-3 px LSF core in this visit
        if not np.all(good[vi, p0 - 3 : p0 + 4]):
            continue
        seg = rd[vi, p0 - half : p0 + half + 1]
        seg_e = np.where(wd[vi, p0 - half : p0 + half + 1] > 0, 1.0 / np.sqrt(np.maximum(wd[vi, p0 - half : p0 + half + 1], 1e-30)), np.inf)
        sig_px, fwhm_kms, rchi2 = _fit_lsf(seg, seg_e)
        nb_ratio = (0.5 * (seg[half - 1] + seg[half + 1]) / seg[half]) if seg[half] > 0 else 0.0

        # Sky spectrum check in HDU 4 for this exact visit
        sk_seg = v_sky[vi, max(0, p0 - 15) : min(n_pix, p0 + 16)]
        sk_med = float(np.nanmedian(sk_seg))
        sk_mad = float(1.4826 * np.nanmedian(np.abs(sk_seg - sk_med)))
        sky_z = float((v_sky[vi, p0] - sk_med) / max(sk_mad, v_skye[vi, p0], 1e-12))

        # True positive contrast above THIS visit's own continuum & comparison-visit telluric dip check
        other_idx = [j for j in range(n_vis) if j != vi]
        other_med_p0 = float(np.nanmedian(f_norm[other_idx, p0]))
        bg_this = float(np.nanmedian(f_norm[vi, max(0, p0 - 30) : min(n_pix, p0 + 31)]))
        excess_above_bg_pct = 100.0 * (float(f_norm[vi, p0]) - bg_this) / max(bg_this, 1e-12)
        oth_dip_pct = 100.0 * (other_med_p0 - bg_this) / max(bg_this, 1e-12)
        mask_or = int(np.bitwise_or.reduce(v_mask[vi, max(0, p0 - 1) : min(n_pix, p0 + 2)]))

        vm = visits[vi]
        bc = float(vm["bc_kms"]) if np.isfinite(vm["bc_kms"]) else 0.0
        # NOTE: APOGEE apStar WAVE is already in the STELLAR REST FRAME!
        w_rest = float(wave[p0])
        w_bary = w_rest * (1.0 + vhelio / C_KMS)
        w_topo = w_rest * (1.0 + (vhelio - bc) / C_KMS)

        dlam_px = w_rest * (APOGEE_DV_KMS / C_KMS)
        line_flux_cgs = peak_flam_17 * 1e-17 * dlam_px * kern_sum
        eirp_w = float(line_flux_to_eirp_w(line_flux_cgs, dist_pc))
        tx10m_w = float(eirp_to_tx_power_w(eirp_w, w_rest, dish_m=10.0))

        lsf_ok = bool(
            np.isfinite(sig_px)
            and (0.60 * APOGEE_SIGMA_LSF_PX <= sig_px <= 1.9 * APOGEE_SIGMA_LSF_PX)
            and (0.45 <= nb_ratio <= 1.15)
            and (np.isfinite(rchi2) and rchi2 < 5.0)
        )
        sky_ok = bool(sky_z < 5.0)
        contrast_ok = bool(excess_above_bg_pct >= 5.0)
        vet_pass = bool(lsf_ok and sky_ok and contrast_ok)

        diff_cands.append(
            {
                "apogee_id": star["apogee_id"],
                "telescope": star["telescope"],
                "field": star["field"],
                "dist_pc": dist_pc,
                "n_visits": n_vis,
                "visit_idx": vi,
                "plate": vm["plate"],
                "mjd": vm["mjd"],
                "fiber": vm["fiber"],
                "jd": vm["jd"],
                "bc_kms": bc,
                "p0": p0,
                "wave_rest_A": w_rest,
                "wave_bary_A": w_bary,
                "wave_topo_A": w_topo,
                "z_diff": z_val,
                "excess_above_bg_pct": excess_above_bg_pct,
                "oth_dip_pct": oth_dip_pct,
                "mask_or": mask_or,
                "nb_ratio": float(nb_ratio),
                "fit_fwhm_kms": fwhm_kms,
                "fit_rchi2": rchi2,
                "sky_z": sky_z,
                "eirp_w": eirp_w,
                "tx10m_w": tx10m_w,
                "contrast_ok": contrast_ok,
                "lsf_ok": lsf_ok,
                "sky_ok": sky_ok,
                "vet_pass": vet_pass,
            }
        )

    return static_cands, diff_cands


def inject_apogee_laser(
    star: dict[str, Any],
    wave_bary_A: float,
    eirp_w: float,
    dist_pc: float,
    visit_indices: list[int] | None = None,
    vel_shifts_kms: list[float] | None = None,
) -> dict[str, Any]:
    """Inject a synthetic unresolved near-IR laser into raw apStar visit fluxes (for injection-recovery)."""
    out = dict(star)
    vf = star["v_flux"].astype(np.float64, copy=True)
    wave = star["wave"]
    n_vis, n_pix = vf.shape
    p0 = int(np.searchsorted(wave, wave_bary_A))
    _, kern_sum = lsf_kernel(APOGEE_SIGMA_LSF_PX, half_width=5)
    from lasertomo.tomography import ERG_S_TO_W, PC_TO_CM

    d_cm = dist_pc * PC_TO_CM
    f_line_cgs = (eirp_w / ERG_S_TO_W) / (4.0 * np.pi * d_cm**2)
    dlam_px = wave[p0] * (APOGEE_DV_KMS / C_KMS)
    peak_flam_17 = (f_line_cgs / (dlam_px * kern_sum)) * 1e17

    v_list = list(range(n_vis)) if visit_indices is None else visit_indices
    half = 6
    for idx_k, vi in enumerate(v_list):
        dv = 0.0 if vel_shifts_kms is None else float(vel_shifts_kms[idx_k])
        center = p0 + dv / APOGEE_DV_KMS
        lo = max(0, int(np.floor(center)) - half)
        hi = min(n_pix, int(np.ceil(center)) + half + 1)
        px = np.arange(lo, hi, dtype=np.float64)
        vf[vi, lo:hi] += peak_flam_17 * np.exp(-0.5 * ((px - center) / APOGEE_SIGMA_LSF_PX) ** 2)

    out["v_flux"] = vf.astype(np.float32)
    return out
