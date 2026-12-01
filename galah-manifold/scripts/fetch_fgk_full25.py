"""Fetch the complete 25-element abundance + Galactic (U,V,W) kinematics matrix for all ~172k quiet FGK dwarfs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from chemtwins.tap import tap_query

OUT = ROOT / "outputs" / "fgk_full25.parquet"
CHUNK_DIR = ROOT / "outputs" / "fgk_full25_chunks"
CHUNK_DIR.mkdir(parents=True, exist_ok=True)

ELEMENTS_25 = [
    "c", "o", "na", "mg", "al", "si", "k", "ca", "sc", "ti",
    "v", "cr", "mn", "co", "ni", "cu", "zn",
    "rb", "y", "zr", "ba", "la", "ce", "nd", "sm",
]


def main() -> None:
    if OUT.exists():
        df = pd.read_parquet(OUT)
        print(f"[fetch_fgk_full25] Already cached {len(df):,} rows in {OUT}", flush=True)
        return

    elem_cols = []
    for el in ELEMENTS_25:
        elem_cols.extend([f"m.{el}_fe", f"m.e_{el}_fe", f"m.flag_{el}_fe"])

    base_cols = [
        "m.sobject_id", "m.gaiadr3_source_id", "m.ra", "m.dec",
        "m.parallax", "m.parallax_error", "m.ruwe", "m.phot_g_mean_mag", "m.bp_rp",
        "m.teff", "m.e_teff", "m.logg", "m.e_logg", "m.fe_h", "m.e_fe_h",
        "m.vsini", "m.vmic", "m.chi2_sp", "m.snr_px_ccd3",
        "m.rv_comp_1", "m.e_rv_comp_1", "m.rv_gaia_dr3", "m.sb2_rv_50",
        "m.a_li", "m.flag_a_li", "m.mass", "m.age",
        "d.U_UVW", "d.V_UVW", "d.W_UVW", "d.ecc", "d.zmax", "d.L_Z",
    ]
    col_sql = ", ".join(base_cols + elem_cols)

    t0 = time.time()
    parts: list[pd.DataFrame] = []
    for ra0 in range(0, 360, 30):
        ra1 = ra0 + 30
        cp = CHUNK_DIR / f"fgk25_{ra0:03d}_{ra1:03d}.parquet"
        if cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        q = f"""
        SELECT {col_sql}
        FROM galah_dr4.mainstartable AS m
        LEFT OUTER JOIN galah_dr4.vacdynamicstable AS d ON m.sobject_id = d.sobject_id
        WHERE m.ra >= {ra0} AND m.ra < {ra1}
          AND m.flag_sp = 0
          AND m.flag_fe_h = 0
          AND m.snr_px_ccd3 >= 40
          AND m.teff BETWEEN 5000 AND 6500
          AND m.logg >= 4.0
          AND m.vsini < 15
          AND m.ruwe < 1.4
        """
        df = tap_query(q, maxrec=100_000, timeout=150)
        df.to_parquet(cp, index=False)
        parts.append(df)
        print(f"  fgk25 RA [{ra0:3d}, {ra1:3d}): {len(df):,} stars ({time.time() - t0:.1f}s)", flush=True)

    full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["gaiadr3_source_id"])
    full.to_parquet(OUT, index=False)
    print(f"[fetch_fgk_full25] Cached {len(full):,} stars x {len(full.columns)} cols in {OUT} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
