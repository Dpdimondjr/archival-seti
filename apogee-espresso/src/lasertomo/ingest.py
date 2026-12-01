"""Streaming multi-threaded ESPRESSO and HARPS S1D cube ingestion (minimal disk footprint)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from lasertomo.eso import ESO_DATA_PORTAL, query_spectra_near

C_KMS = 299792.458


def _compute_bary_fallback(
    ra_deg: float,
    dec_deg: float,
    mjd_obs: float,
    exptime_s: float,
    collection: str,
) -> tuple[float, float]:
    """Compute exact (bjd_tdb, berv_kms) at Paranal (ESPRESSO) or La Silla (HARPS) if header lacks them."""
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    import astropy.units as u

    # Paranal Observatory (VLT/ESPRESSO) vs La Silla Observatory (3.6m/HARPS)
    if collection.upper() == "HARPS":
        loc = EarthLocation.from_geodetic(lon=-70.7345 * u.deg, lat=-29.2584 * u.deg, height=2400.0 * u.m)
    else:
        loc = EarthLocation.from_geodetic(lon=-70.4045 * u.deg, lat=-24.6275 * u.deg, height=2635.0 * u.m)

    mjd_mid = mjd_obs + (0.5 * exptime_s / 86400.0 if np.isfinite(exptime_s) else 0.0)
    t = Time(mjd_mid, format="mjd", scale="utc", location=loc)
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    ltt = t.light_travel_time(sc, kind="barycentric")
    bjd_tdb = float((t.tdb + ltt).jd)
    berv_kms = float(sc.radial_velocity_correction(obstime=t).to_value(u.km / u.s))
    return bjd_tdb, berv_kms


def _fetch_one(
    dp_id: str,
    collection: str = "ESPRESSO",
    ra_deg: float = np.nan,
    dec_deg: float = np.nan,
    timeout: int = 120,
) -> dict[str, Any]:
    """Download one ESPRESSO or HARPS S1D FITS file into memory and extract compact arrays + metadata."""
    from astropy.io import fits

    url = f"{ESO_DATA_PORTAL}/{dp_id}"
    last_err: Exception | None = None
    for _ in range(3):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            with fits.open(io.BytesIO(resp.content)) as hdul:
                h0 = hdul[0].header
                d = hdul[1].data
                col_names = set(d.columns.names)
                wave = np.asarray(d["WAVE"][0] if d["WAVE"].ndim > 1 else d["WAVE"], dtype=np.float64)
                flux = np.asarray(d["FLUX"][0] if d["FLUX"].ndim > 1 else d["FLUX"], dtype=np.float32)

                if "ERR" in col_names:
                    err = np.asarray(d["ERR"][0] if d["ERR"].ndim > 1 else d["ERR"], dtype=np.float32)
                else:
                    err = np.full_like(flux, np.nan, dtype=np.float32)

                # HARPS S1D often has all-NaN ERR; initialize from Poisson sqrt(max(flux, 1))
                # (empirical per-pixel variance calibration in residuals.py refines exact sigma).
                if np.isfinite(err).mean() < 0.1:
                    pos_med = float(np.nanmedian(flux[np.isfinite(flux) & (flux > 0)])) if np.any(flux > 0) else 1.0
                    floor = max(pos_med * 0.01, 1e-12)
                    err = np.sqrt(np.maximum(flux, floor)).astype(np.float32)

                if "QUAL" in col_names:
                    qual = np.asarray(d["QUAL"][0] if d["QUAL"].ndim > 1 else d["QUAL"], dtype=np.int32)
                    good = (qual == 0) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
                else:
                    good = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux != 0.0)

                # Extract BJD / BERV / RV across ESPRESSO (ESO QC ...), HARPS (ESO DRS ...), and esotk fallbacks
                mjd_obs = float(h0.get("MJD-OBS", np.nan))
                exptime = float(h0.get("EXPTIME", np.nan))
                bjd = float(h0.get("ESO QC BJD", h0.get("ESO DRS BJD", np.nan)))
                berv = float(h0.get("ESO QC BERV", h0.get("ESO DRS BERV", np.nan)))
                if (not np.isfinite(bjd) or not np.isfinite(berv)) and np.isfinite(mjd_obs) and np.isfinite(ra_deg):
                    bjd_fb, berv_fb = _compute_bary_fallback(ra_deg, dec_deg, mjd_obs, exptime, collection)
                    if not np.isfinite(bjd):
                        bjd = bjd_fb
                    if not np.isfinite(berv):
                        berv = berv_fb
                elif not np.isfinite(bjd) and np.isfinite(mjd_obs):
                    bjd = mjd_obs + 2400000.5
                ccf_rv = h0.get("ESO QC CCF RV", h0.get("ESO DRS CCF RVC", h0.get("ESO DRS CCF RV", np.nan)))

                meta = {
                    "dp_id": dp_id,
                    "collection": collection,
                    "object": str(h0.get("OBJECT", "")),
                    "date_obs": str(h0.get("DATE-OBS", "")),
                    "mjd_obs": mjd_obs,
                    "bjd": float(bjd),
                    "berv_kms": float(berv),
                    "ccf_rv_kms": float(ccf_rv),
                    "exptime": exptime,
                    "spec_res": float(h0.get("SPEC_RES", 140000.0 if collection == "ESPRESSO" else 115000.0)),
                    "ins_mode": str(h0.get("ESO INS MODE", collection)),
                    "raw_catg": str(h0.get("ESO PRO REC1 RAW1 CATG", "")),
                    "prog_id": str(h0.get("PROG_ID", "")),
                    "procsoft": str(h0.get("PROCSOFT", "")),
                    "good_frac": float(good.mean()),
                }
            return {"wave": wave, "flux": flux, "err": err, "good": good, "meta": meta}
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to fetch {dp_id} after 3 attempts: {last_err}")


def ingest_target(
    hostname: str,
    ra_deg: float,
    dec_deg: float,
    out_dir: Path,
    collection: str = "ESPRESSO",
    radius_arcsec: float = 120.0,
    max_epochs: int | None = None,
    min_snr: float = 10.0,
    workers: int = 6,
    overwrite: bool = False,
) -> Path:
    """Download public ESPRESSO or HARPS spectra for a host and save a compact uniform-dv cube."""
    slug = hostname.lower().replace(" ", "_").replace("'", "")
    coll_tag = collection.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    cube_path = out_dir / f"{slug}_{coll_tag}_cube.npz"
    meta_path = out_dir / f"{slug}_{coll_tag}_meta.csv"

    # Backwards-compatible reuse of legacy Proxima ESPRESSO cache name
    legacy_cube = out_dir / f"{slug}_cube.npz"
    legacy_meta = out_dir / f"{slug}_meta.csv"
    if collection == "ESPRESSO" and not cube_path.exists() and legacy_cube.exists() and legacy_meta.exists() and not overwrite:
        return legacy_cube

    if cube_path.exists() and meta_path.exists() and not overwrite:
        print(f"[ingest] Reusing cached cube: {cube_path}")
        return cube_path

    df = query_spectra_near(ra_deg, dec_deg, collection=collection, radius_arcsec=radius_arcsec)
    if len(df) == 0:
        raise RuntimeError(f"No public {collection} spectra found for {hostname}")
    if min_snr > 0 and "snr" in df.columns:
        df = df[df["snr"].fillna(0) >= min_snr].copy()
    # Keep modal resolution power (e.g., avoid mixing R=80,000 EGGS with R=115,000 HAM on HARPS, or UHR with HR)
    if "em_res_power" in df.columns and len(df) > 0:
        modal_res = df["em_res_power"].mode().iloc[0]
        df = df[df["em_res_power"] == modal_res].copy()
    df = df.sort_values("t_min").reset_index(drop=True)
    if max_epochs is not None and len(df) > max_epochs:
        # Select highest-SNR epochs spanning full time baseline (keep top-SNR uniformly across time!)
        # Stratified selection across time bins preserves orbital phase & BERV coverage
        bins = np.array_split(df.index.to_numpy(), max_epochs)
        pick_idx = [int(df.loc[b, "snr"].fillna(0).idxmax()) for b in bins if len(b) > 0]
        df = df.loc[sorted(set(pick_idx))].reset_index(drop=True)

    dp_ids = df["dp_id"].tolist()
    print(f"[ingest] Fetching {len(dp_ids)} {collection} spectra for {hostname} ({workers} threads)...")
    results: dict[str, dict[str, Any]] = {}
    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, dp, collection, ra_deg, dec_deg): dp for dp in dp_ids}
        done = 0
        for fut in as_completed(futs):
            dp = futs[fut]
            done += 1
            try:
                results[dp] = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed.append((dp, str(exc)))
            if done % 25 == 0 or done == len(dp_ids):
                print(f"[ingest]   {done}/{len(dp_ids)} fetched ({len(failed)} failed)", flush=True)

    ordered = [results[dp] for dp in dp_ids if dp in results]
    if len(ordered) < 5:
        raise RuntimeError(f"Only {len(ordered)} spectra fetched for {hostname} ({collection})")

    # Check if native grid is already uniform in log-wavelength (velocity); if not (e.g. HARPS), build uniform 0.5 km/s grid
    w0 = ordered[0]["wave"]
    dv_arr = C_KMS * np.diff(w0) / w0[:-1]
    is_uniform_v = (np.std(dv_arr) / np.median(dv_arr)) < 1e-3
    if is_uniform_v:
        ref_wave = w0
        dv_kms = float(np.median(dv_arr))
    else:
        dv_kms = 0.5
        w_min = max(float(w0[0]), 3782.0)
        w_max = min(float(w0[-1]), 6912.0)
        n_grid = int(np.floor(np.log(w_max / w_min) / (dv_kms / C_KMS)))
        ref_wave = w_min * np.exp((dv_kms / C_KMS) * np.arange(n_grid, dtype=np.float64))

    n_ep = len(ordered)
    n_pix = len(ref_wave)

    flux = np.zeros((n_ep, n_pix), dtype=np.float32)
    err = np.zeros((n_ep, n_pix), dtype=np.float32)
    good = np.zeros((n_ep, n_pix), dtype=np.bool_)
    metas: list[dict[str, Any]] = []

    n_resampled = 0
    for i, item in enumerate(ordered):
        w = item["wave"]
        if len(w) == n_pix and np.allclose(w, ref_wave, rtol=0, atol=1e-6):
            flux[i] = item["flux"]
            err[i] = item["err"]
            good[i] = item["good"]
        else:
            n_resampled += 1
            g = item["good"]
            in_bounds = (ref_wave >= w[0]) & (ref_wave <= w[-1])
            f_clean = np.where(np.isfinite(item["flux"]), item["flux"], 0.0)
            e_clean = np.where(np.isfinite(item["err"]), item["err"], 0.0)
            flux[i] = np.interp(ref_wave, w, f_clean).astype(np.float32)
            err[i] = np.interp(ref_wave, w, e_clean).astype(np.float32)
            g_interp = np.interp(ref_wave, w, g.astype(np.float32)) > 0.99
            good[i] = in_bounds & g_interp & np.isfinite(flux[i]) & (err[i] > 0)
        metas.append(item["meta"])

    meta_df = pd.DataFrame(metas)
    snr_map = dict(zip(df["dp_id"], df["snr"]))
    meta_df["obscore_snr"] = meta_df["dp_id"].map(snr_map)

    # Drop any epoch missing finite BJD or BERV
    valid_ep = np.isfinite(meta_df["bjd"].to_numpy()) & np.isfinite(meta_df["berv_kms"].to_numpy())
    flux = flux[valid_ep]
    err = err[valid_ep]
    good = good[valid_ep]
    meta_df = meta_df.loc[valid_ep].reset_index(drop=True)

    order = np.argsort(meta_df["bjd"].to_numpy())
    flux = flux[order]
    err = err[order]
    good = good[order]
    meta_df = meta_df.iloc[order].reset_index(drop=True)

    print(
        f"[ingest] Built {collection} cube {flux.shape} (dv={dv_kms:.4f} km/s, resampled={n_resampled}, "
        f"R={float(meta_df['spec_res'].median()):.0f})",
        flush=True,
    )

    np.savez(cube_path, wave=ref_wave, flux=flux, err=err, good=good, dv_kms=np.array(dv_kms))
    meta_df.to_csv(meta_path, index=False)
    return cube_path


def load_cube(out_dir: Path, hostname: str, collection: str = "ESPRESSO") -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load cached target cube and metadata."""
    slug = hostname.lower().replace(" ", "_").replace("'", "")
    coll_tag = collection.lower()
    cube_path = out_dir / f"{slug}_{coll_tag}_cube.npz"
    meta_path = out_dir / f"{slug}_{coll_tag}_meta.csv"
    if collection == "ESPRESSO" and not cube_path.exists():
        cube_path = out_dir / f"{slug}_cube.npz"
        meta_path = out_dir / f"{slug}_meta.csv"
    data = dict(np.load(cube_path))
    meta = pd.read_csv(meta_path)
    return data, meta
