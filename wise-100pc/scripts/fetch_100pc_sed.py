"""Fetch 100 pc clean FGK dwarfs from AIP Gaia DR3 TAP and join AllWISE + 2MASS photometry from IRSA TAP."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gaia" / "src"))
from achromatic.archive import AIP, Tap

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"


def query_aip_parquet(adql: str, timeout: int = 600, retries: int = 3) -> pd.DataFrame:
    tap = Tap(base=AIP, queue="2h", result_format="parquet")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return tap.query(adql)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"AIP async TAP failed: {last_err}") from last_err


def query_tap_csv(url: str, adql: str, timeout: int = 180, retries: int = 4, extra: dict | None = None) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
            if extra:
                payload.update(extra)
            r = requests.post(url, data=payload, timeout=timeout)
            r.raise_for_status()
            txt = r.text
            if txt.lstrip().startswith("<") and ("ERROR" in txt[:1500] or "QUERY_STATUS" in txt[:1500]):
                raise RuntimeError(f"TAP error: {txt[:600]}")
            return pd.read_csv(io.StringIO(txt), low_memory=False)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"TAP failed: {last_err}") from last_err


def fetch_gaia_100pc_fgk() -> pd.DataFrame:
    """Query AIP Gaia DR3 for all clean FGK dwarfs within 100 pc with AllWISE best-neighbour match."""
    out_p = OUT / "gaia_100pc_fgk.parquet"
    if out_p.exists():
        df = pd.read_parquet(out_p)
        print(f"[Track B] Loaded cached Gaia 100 pc FGK sample: {len(df):,} stars", flush=True)
        return df

    # Single all-sky async AIP job (QUEUE=2h, parquet format) — clean and avoids sync timeout!
    q = """
    SELECT gs.source_id, gs.ra, gs.dec, gs.l, gs.b,
           gs.parallax, gs.parallax_error, gs.parallax_over_error,
           gs.pmra, gs.pmdec, gs.ruwe, gs.non_single_star,
           gs.phot_g_mean_mag, gs.phot_bp_mean_mag, gs.phot_rp_mean_mag, gs.bp_rp,
           gs.phot_bp_rp_excess_factor, gs.ipd_frac_multi_peak,
           gs.radial_velocity, gs.teff_gspphot, gs.logg_gspphot, gs.mh_gspphot, gs.ag_gspphot,
           aw.original_ext_source_id AS wise_designation, aw.angular_distance AS wise_ang_dist_arcsec
    FROM gaiadr3.gaia_source AS gs
    JOIN gaiadr3.allwise_best_neighbour AS aw ON aw.source_id = gs.source_id
    WHERE gs.parallax >= 10.0
      AND gs.parallax_over_error >= 15.0
      AND gs.ruwe < 1.4
      AND gs.bp_rp BETWEEN 0.45 AND 1.85
      AND gs.phot_g_mean_mag < 14.5
      AND aw.number_of_neighbours = 1
      AND aw.number_of_mates = 0
    """
    t0 = time.time()
    print("[Track B] Submitting all-sky 100 pc Gaia DR3 x AllWISE async job to AIP...", flush=True)
    df = query_aip_parquet(q)
    mg = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
    full = df[(mg >= 3.0) & (mg <= 8.5)].drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    full.to_parquet(out_p, index=False)
    print(f"[Track B] Cached {len(full):,} clean 100 pc FGK stars in {out_p} ({time.time() - t0:.1f}s)", flush=True)
    return full


def fetch_irsa_allwise(gaia_df: pd.DataFrame, batch_size: int = 2000) -> pd.DataFrame:
    """Fetch AllWISE (W1-W4 + quality/chi2/flags + 2MASS J,H,Ks) from IRSA TAP via spatial UPLOAD."""
    out_p = OUT / "allwise_100pc.parquet"
    if out_p.exists():
        df = pd.read_parquet(out_p)
        print(f"[Track B] Loaded cached AllWISE photometry: {len(df):,} rows", flush=True)
        return df

    chunk_dir = OUT / "wise_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    g = gaia_df[["source_id", "ra", "dec", "pmra", "pmdec", "wise_designation"]].copy().reset_index(drop=True)
    cdec = np.cos(np.deg2rad(g["dec"].to_numpy(float)))
    g["ra10"] = g["ra"].to_numpy(float) - (g["pmra"].to_numpy(float) * 5.5 / 3.6e6) / np.maximum(cdec, 0.1)
    g["dec10"] = g["dec"].to_numpy(float) - (g["pmdec"].to_numpy(float) * 5.5 / 3.6e6)

    n_batches = (len(g) + batch_size - 1) // batch_size
    parts: list[pd.DataFrame] = []
    t0 = time.time()

    cols = (
        "u.sid, w.designation, w.ra AS wise_ra, w.dec AS wise_dec, "
        "w.w1mpro, w.w1sigmpro, w.w1snr, w.w1rchi2, "
        "w.w2mpro, w.w2sigmpro, w.w2snr, w.w2rchi2, "
        "w.w3mpro, w.w3sigmpro, w.w3snr, w.w3rchi2, "
        "w.w4mpro, w.w4sigmpro, w.w4snr, w.w4rchi2, "
        "w.cc_flags, w.ext_flg, w.ph_qual, w.nb, w.na, "
        "w.j_m_2mass, w.j_msig_2mass, w.h_m_2mass, w.h_msig_2mass, w.k_m_2mass, w.k_msig_2mass"
    )
    adql = (
        f"SELECT {cols} FROM allwise_p3as_psd w, TAP_UPLOAD.t u "
        "WHERE CONTAINS(POINT('ICRS', w.ra, w.dec), CIRCLE('ICRS', u.ra, u.dec, 0.0014)) = 1"
    )

    for b in range(n_batches):
        cp = chunk_dir / f"wise_u_{b:04d}.parquet"
        if cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        sub = g.iloc[b * batch_size : (b + 1) * batch_size]
        rows_xml = "".join(
            f"<TR><TD>{int(r.source_id)}</TD><TD>{r.ra10:.6f}</TD><TD>{r.dec10:.6f}</TD></TR>"
            for r in sub.itertuples()
        )
        vot = (
            '<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            '<RESOURCE><TABLE name="t">'
            '<FIELD name="sid" datatype="long"/><FIELD name="ra" datatype="double"/><FIELD name="dec" datatype="double"/>'
            f"<DATA><TABLEDATA>{rows_xml}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
        )
        last_err: Exception | None = None
        df = pd.DataFrame()
        for attempt in range(4):
            try:
                r = requests.post(
                    IRSA_TAP,
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "UPLOAD": "t,param:mytab", "QUERY": adql},
                    files={"mytab": ("t.xml", vot.encode(), "application/x-votable+xml")},
                    timeout=120,
                )
                r.raise_for_status()
                if r.text.lstrip().startswith("<") and "ERROR" in r.text[:1200]:
                    raise RuntimeError(r.text[:400])
                df = pd.read_csv(io.StringIO(r.text), low_memory=False)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(3.0 * (attempt + 1))
        else:
            raise RuntimeError(f"IRSA UPLOAD batch {b} failed: {last_err}") from last_err

        df.to_parquet(cp, index=False)
        parts.append(df)
        print(f"  [IRSA AllWISE UPLOAD] batch {b + 1:2d}/{n_batches}: {len(df):,} rows ({time.time() - t0:.1f}s)", flush=True)

    full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["sid", "designation"])
    full.to_parquet(out_p, index=False)
    print(f"[Track B] Cached {len(full):,} AllWISE+2MASS rows in {out_p} ({time.time() - t0:.1f}s)", flush=True)
    return full


def main() -> None:
    g = fetch_gaia_100pc_fgk()
    w = fetch_irsa_allwise(g)
    merged = g.merge(w, left_on="wise_designation", right_on="designation", how="inner")
    merged.to_parquet(OUT / "fgk_100pc_gaia_2mass_allwise.parquet", index=False)
    print(f"[Track B] Joined master 100 pc catalog: {len(merged):,} stars!", flush=True)


if __name__ == "__main__":
    main()
