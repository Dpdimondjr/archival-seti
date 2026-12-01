"""Forensic vetting for Track B 100 pc mid-IR Dyson/waste-heat candidates:
  1. 12" Gaia DR3 bright/red neighbor cone check (vetoes WISE W3/W4 PSF blends);
  2. Proper-motion co-movement check (Gaia DR3 2016 vs AllWISE 2010 astrometric shift vs expected 5.5-yr PM:
     a real circumstellar/Dyson source moves WITH the nearby star; a background galaxy/DOG stays fixed!);
  3. SIMBAD Harvard mirror object-type & debris-disk/young-star classification.
"""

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
SIMBAD_TAP = "https://simbad.harvard.edu/simbad/sim-tap/sync"


def check_gaia_12arcsec_neighbors(cands: pd.DataFrame) -> pd.DataFrame:
    """Query AIP Gaia DR3 sync TAP with indexed spatial CIRCLE per candidate (0.3s each)."""
    out_rows = []
    for _, r in cands.iterrows():
        sid = int(r["source_id"])
        ra0, dec0, g0 = float(r["ra"]), float(r["dec"]), float(r["phot_g_mean_mag"])
        q = f"""
        SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax
        FROM gaiadr3.gaia_source
        WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.6f}, {dec0:.6f}, 0.0034))
        """
        n12, min_dg, min_sep, max_bprp = 0, np.nan, np.nan, np.nan
        try:
            resp = requests.post(
                f"{AIP}/sync",
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "parquet", "QUERY": q},
                timeout=20,
            )
            if resp.status_code == 200:
                nbrs = pd.read_parquet(io.BytesIO(resp.content))
                cdec = np.cos(np.deg2rad(dec0))
                sep = np.hypot((nbrs["ra"].to_numpy(float) - ra0) * cdec, nbrs["dec"].to_numpy(float) - dec0) * 3600.0
                m = (nbrs["source_id"].to_numpy(np.int64) != sid) & (sep <= 12.0)
                sub = nbrs[m]
                n12 = int(len(sub))
                if n12 > 0:
                    dg = sub["phot_g_mean_mag"].to_numpy(float) - g0
                    min_dg = float(np.nanmin(dg))
                    min_sep = float(np.min(sep[m]))
                    max_bprp = float(np.nanmax(sub["bp_rp"].fillna(0).to_numpy(float)))
        except Exception:  # noqa: BLE001
            pass
        out_rows.append({
            "source_id": sid,
            "n_gaia_nbr_12as": n12,
            "min_nbr_sep_as": min_sep,
            "min_nbr_dg": min_dg,
            "max_nbr_bprp": max_bprp,
            "has_bright_or_red_blend": bool(n12 > 0 and ((np.isfinite(min_dg) and min_dg < 5.0) or (np.isfinite(max_bprp) and max_bprp > 2.2))),
        })
        time.sleep(0.15)
    print(f"  [Gaia 12\" neighbors] Checked {len(out_rows)} candidates.", flush=True)
    return pd.DataFrame(out_rows)


def check_simbad(cands: pd.DataFrame) -> pd.DataFrame:
    """Query Harvard SIMBAD TAP for known debris disks, YSOs, binaries, or active stars."""
    rows = []
    for _, r in cands.iterrows():
        sid = int(r["source_id"])
        ra, dec = float(r["ra"]), float(r["dec"])
        q = f"""
        SELECT TOP 1 main_id, otype, sp_type, otypes
        FROM basic
        WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.0025)) = 1
        """
        main_id, otype, sp_type, otypes = "", "", "", ""
        try:
            resp = requests.post(SIMBAD_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=8)
            if resp.status_code == 200 and len(resp.text.splitlines()) > 1:
                df = pd.read_csv(io.StringIO(resp.text))
                if len(df):
                    main_id = str(df.loc[0, "main_id"])
                    otype = str(df.loc[0, "otype"])
                    sp_type = str(df.loc[0, "sp_type"])
                    otypes = str(df.loc[0, "otypes"])
        except Exception:  # noqa: BLE001
            pass
        rows.append({"source_id": sid, "simbad_id": main_id, "simbad_otype": otype, "simbad_sp": sp_type, "simbad_otypes": otypes})
    return pd.DataFrame(rows)


def main() -> None:
    cands = pd.read_parquet(OUT / "dyson_candidates_raw.parquet")
    # Vet all strong mid-IR excess candidates: dyson_z >= 5.0 (or top 80 by dyson_z)
    top = cands[cands["dyson_z"] >= 5.0].copy()
    if len(top) > 80:
        top = top.head(80).copy()
    print(f"[Vet Track B] Forensically vetting {len(top)} candidates (dyson_z >= 5.0)...", flush=True)

    # 1. Proper-motion co-movement check: Gaia DR3 (epoch 2016.0) propagated back 5.5 yr to AllWISE (2010.5)
    #    Compare observed (Gaia - AllWISE) offset against BOTH:
    #    - moving-star model (offset_at_2010_5 = 0 after PM propagation)
    #    - stationary background-galaxy model (if excess dominated W3/W4, centroid lags behind PM!)
    dt_yr = 5.5
    cdec = np.cos(np.deg2rad(top["dec"].to_numpy(float)))
    ra_2010 = top["ra"].to_numpy(float) - (top["pmra"].to_numpy(float) * dt_yr / 3.6e6) / np.maximum(cdec, 0.1)
    dec_2010 = top["dec"].to_numpy(float) - (top["pmdec"].to_numpy(float) * dt_yr / 3.6e6)
    top["pm_prop_offset_as"] = np.hypot((ra_2010 - top["wise_ra"].to_numpy(float)) * cdec, dec_2010 - top["wise_dec"].to_numpy(float)) * 3600.0
    top["raw_2016_offset_as"] = np.hypot((top["ra"].to_numpy(float) - top["wise_ra"].to_numpy(float)) * cdec, top["dec"].to_numpy(float) - top["wise_dec"].to_numpy(float)) * 3600.0

    # 2. 12" Gaia neighbor check
    nbr_df = check_gaia_12arcsec_neighbors(top)
    top = top.merge(nbr_df, on="source_id", how="left")

    # 3. SIMBAD check
    sim_df = check_simbad(top)
    top = top.merge(sim_df, on="source_id", how="left")

    # 4. Classify every vetted candidate transparently
    labels = []
    for _, r in top.iterrows():
        ot = str(r.get("simbad_otypes", "")) + " " + str(r.get("simbad_otype", ""))
        if r.get("has_bright_or_red_blend", False):
            labels.append("GAIA_12AS_BLEND")
        elif r["pm_prop_offset_as"] > 1.2:
            labels.append("ASTROMETRIC_OFFSET_BG")
        elif any(tok in ot for tok in ("Y*O", "TT*", "Or*", "BY*", "RS*", "Fl*", "Em*", "PM*", "pr*", "Ro*", "Ae*", "Be*")):
            # Check specifically for young/active/debris-disk markers
            if any(tok in ot for tok in ("Y*O", "TT*", "Or*", "pr*", "Ae*", "Be*")):
                labels.append("KNOWN_YOUNG_OR_YSO")
            else:
                labels.append("ACTIVE_OR_DEBRIS_CAND")
        elif abs(float(r["b"])) < 10.0 and float(r["z_w3"]) < 4.0 and float(r["z_w4"]) >= 5.0:
            labels.append("GALACTIC_PLANE_W4_CIRRUS")
        else:
            labels.append("CLEAN_MIDIR_EXCESS")
    top["vet_class"] = labels

    top.to_parquet(OUT / "dyson_candidates_vetted.parquet", index=False)
    top.to_csv(OUT / "dyson_candidates_vetted.csv", index=False)

    print("\n=== TRACK B FORENSIC VETTING BREAKDOWN ===")
    print(top["vet_class"].value_counts().to_string())
    cols = [
        "source_id", "simbad_id", "simbad_otype", "dist_pc", "mg", "bp_rp", "b",
        "ex_w3_mag", "z_w3", "ex_w4_mag", "z_w4", "dyson_t_k", "dyson_gamma", "dyson_z",
        "n_gaia_nbr_12as", "pm_prop_offset_as", "vet_class",
    ]
    print("\nTop 30 Vetted Candidates:")
    print(top[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
