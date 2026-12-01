"""End-to-end GALAH DR4 wide-binary chemical-twin & quiet-FGK heavy-element anomaly pipeline.

Steps:
  1. fetch-astrom : Pull all-sky GALAH DR4 astrometry/kinematics (~720k stars) via Data Central TAP.
  2. match        : Run 6D physical wide-binary matcher + RA-shifted chance-alignment null calibration.
  3. fetch-abund  : Pull ALL 30 elemental abundances + errors + flags for every wide-binary member.
  4. fetch-fgk    : Pull ALL ~172k quiet disk FGK dwarfs for Mode C3 (single-star heavy-element screen).
  5. analyze      : Run Modes C1 (isolated heavy/fissile twin spikes), C2 (Tc engulfment vs non-Tc),
                    and C3 (quiet FGK single-star outliers) and save ranked candidate tables.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from chemtwins.anomalies import (
    BULK_ELEMENTS,
    HEAVY_ELEMENTS,
    calibrate_empirical_twin_scatter,
    score_chemical_twins,
    screen_single_fgk_outliers,
)
from chemtwins.binaries import find_wide_binaries, run_ra_shifted_null
from chemtwins.tap import (
    fetch_allsky_astrometry,
    fetch_full_abundances_for_sobjects,
    fetch_quiet_fgk_dwarfs,
)

OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def step_fetch_astrom() -> Path:
    p = OUT / "galah_dr4_astrom.parquet"
    t0 = time.time()
    df = fetch_allsky_astrometry(p, ra_step=15)
    print(f"[fetch-astrom] {len(df):,} GALAH DR4 stars cached in {p} ({time.time() - t0:.1f}s)", flush=True)
    return p


def step_match() -> tuple[pd.DataFrame, pd.DataFrame]:
    astrom = pd.read_parquet(OUT / "galah_dr4_astrom.parquet")
    t0 = time.time()
    # Search bound wide binaries (<= 50k AU) AND tight-3D conatal pairs (50k-200k AU, ~1 pc)
    pairs = find_wide_binaries(astrom, min_sep_arcsec=2.0, max_sep_au=200_000.0, max_ang_deg=2.0)
    null_raw = run_ra_shifted_null(astrom, ra_shift_deg=1.5, min_sep_arcsec=2.0, max_sep_au=200_000.0, max_ang_deg=2.0)
    exp_false = 0.5 * len(null_raw)
    purity = 1.0 - exp_false / max(len(pairs), 1)
    p50 = pairs[pairs["sep_au"] <= 50_000.0]
    n50 = 0.5 * len(null_raw[null_raw["sep_au"] <= 50_000.0]) if len(null_raw) else 0.0
    pairs.to_parquet(OUT / "wide_binaries_all.parquet", index=False)
    null_raw.to_parquet(OUT / "wide_binaries_null.parquet", index=False)
    meta = {
        "n_input_stars": int(len(astrom)),
        "n_unique_gaia": int(astrom["gaiadr3_source_id"].nunique()),
        "n_physical_pairs_200k": int(len(pairs)),
        "expected_chance_200k": float(exp_false),
        "purity_200k": float(purity),
        "n_bound_binaries_50k": int(len(p50)),
        "expected_chance_50k": float(n50),
        "purity_50k": float(1.0 - n50 / max(len(p50), 1)),
        "n_pairs_under_10k_au": int((pairs["sep_au"] <= 10_000.0).sum()) if len(pairs) else 0,
    }
    (OUT / "binary_match_summary.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[match] {len(pairs):,} co-moving pairs <=200k AU (purity {100 * purity:.2f}%, null={exp_false:.1f}) | "
        f"{len(p50):,} bound binaries <=50k AU (purity {100 * meta['purity_50k']:.2f}%, null={n50:.1f}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return pairs, null_raw


def step_fetch_abund() -> pd.DataFrame:
    pairs = pd.read_parquet(OUT / "wide_binaries_all.parquet")
    sids = sorted(set(pairs["sobject_id_1"].astype(int)).union(set(pairs["sobject_id_2"].astype(int))))
    print(f"[fetch-abund] Fetching full 30-element GALAH DR4 abundances for {len(sids):,} binary members...", flush=True)
    df = fetch_full_abundances_for_sobjects(sids, OUT / "wide_binary_abundances.parquet")
    print(f"[fetch-abund] Cached {len(df):,} stars with full abundances.", flush=True)
    return df


def step_fetch_fgk() -> pd.DataFrame:
    t0 = time.time()
    df = fetch_quiet_fgk_dwarfs(OUT / "quiet_fgk_dwarfs.parquet", ra_step=30)
    print(f"[fetch-fgk] Cached {len(df):,} quiet FGK dwarfs ({time.time() - t0:.1f}s).", flush=True)
    return df


def step_analyze() -> None:
    pairs = pd.read_parquet(OUT / "wide_binaries_all.parquet")
    abund = pd.read_parquet(OUT / "wide_binary_abundances.parquet")

    # Join star 1 & star 2 full abundances onto the physical pair table
    a1 = abund.add_suffix("_1")
    a2 = abund.add_suffix("_2")
    merged = pairs.merge(a1, on="sobject_id_1", how="inner", suffixes=("", "_dup1"))
    merged = merged.merge(a2, on="sobject_id_2", how="inner", suffixes=("", "_dup2"))
    # Drop any duplicate suffix columns created by overlapping base metadata
    drop_cols = [c for c in merged.columns if c.endswith("_dup1") or c.endswith("_dup2")]
    if drop_cols:
        merged = merged.drop(columns=drop_cols)

    # Clean quality-vetted wide binaries (both flag_sp == 0, flag_fe_h == 0, SNR >= 30, vsini < 20)
    q_clean = (
        (merged["flag_sp_1"] == 0)
        & (merged["flag_sp_2"] == 0)
        & (merged["flag_fe_h_1"] == 0)
        & (merged["flag_fe_h_2"] == 0)
        & (merged["snr_1"] >= 30)
        & (merged["snr_2"] >= 30)
        & (merged["vsini_1"] < 20)
        & (merged["vsini_2"] < 20)
    )
    clean_pairs = merged[q_clean].copy().reset_index(drop=True)

    # Primary Twin Sample: |Delta Teff| <= 300 K AND |Delta logg| <= 0.35 (cancels 3D/NLTE systematics!)
    is_twin = (clean_pairs["dteff"] <= 300.0) & (clean_pairs["dlogg"] <= 0.35)
    twins = clean_pairs[is_twin].copy().reset_index(drop=True)

    # Strict single-star twins (RUWE < 1.4 on both) for calibrating empirical differential scatter!
    single_twins = twins[(twins["ruwe_1"] < 1.4) & (twins["ruwe_2"] < 1.4)]
    all_els = sorted(set(BULK_ELEMENTS + HEAVY_ELEMENTS + ["c", "o", "zn", "k", "cu"]))
    emp_scatter = calibrate_empirical_twin_scatter(single_twins, all_els)
    (OUT / "empirical_twin_scatter.json").write_text(json.dumps(emp_scatter, indent=2))

    scored_twins = score_chemical_twins(twins, emp_scatter=emp_scatter)
    scored_all = score_chemical_twins(clean_pairs, emp_scatter=emp_scatter)

    scored_twins.to_parquet(OUT / "scored_twins.parquet", index=False)
    scored_all.to_parquet(OUT / "scored_clean_binaries.parquet", index=False)

    print(f"\n=== WIDE BINARY SUMMARY ===", flush=True)
    print(f"Total 6D physical wide binaries   : {len(pairs):,}")
    print(f"Spectroscopically clean binaries  : {len(clean_pairs):,}")
    print(f"Spectroscopic twins (dT<=300,dg<=.35): {len(twins):,} (both RUWE<1.4: {len(single_twins):,})")
    print("Empirical 1-sigma differential scatter across clean twins (dex):")
    for el in ["mg", "si", "ca", "ti", "ni", "ba", "la", "ce", "y", "zr", "nd", "sm", "eu", "mo", "ru", "rb"]:
        if el in emp_scatter:
            print(f"  {el:>2s}: {emp_scatter[el]:.3f} dex")
    print("\nTwin class breakdown:")
    print(scored_twins["class_label"].value_counts().to_string())

    # Top Mode C1 isolated heavy-element candidates
    iso = scored_twins[scored_twins["class_label"] == "ISOLATED_HEAVY_CAND"].sort_values("abs_top_heavy_z", ascending=False)
    iso.to_csv(OUT / "mode_c1_isolated_heavy_twins.csv", index=False)
    print(f"\nMode C1 ISOLATED_HEAVY_CAND twins: {len(iso)}")
    if len(iso):
        cols = ["sobject_id_1", "sobject_id_2", "dist_pc", "sep_au", "dteff", "dfe_h", "bulk_rms_dex", "ruwe_max", "top_heavy_el", "top_heavy_dex", "top_heavy_z", "n_s_coherent"]
        print(iso[cols].head(20).to_string(index=False))

    # Top AGB Ba-star twins (astrophysical control!)
    agb = scored_twins[scored_twins["class_label"] == "AGB_BA_STAR"].sort_values("abs_top_heavy_z", ascending=False)
    agb.to_csv(OUT / "agb_barium_twins.csv", index=False)
    print(f"\nAGB s-process Ba-star twins (astrophysical control): {len(agb)}")
    if len(agb):
        cols = ["sobject_id_1", "sobject_id_2", "dist_pc", "sep_au", "dfe_h", "ruwe_max", "s_mean_dex", "n_s_coherent", "top_heavy_el", "top_heavy_dex", "c_diff_dex"]
        print(agb[cols].head(15).to_string(index=False))

    # Top Mode C2 Tc planet-engulfment twins (astrophysical control!)
    tc_cands = scored_twins[scored_twins["tc_z"].abs() >= 3.0].sort_values("tc_z", key=lambda s: s.abs(), ascending=False)
    tc_cands.to_csv(OUT / "mode_c2_tc_twins.csv", index=False)
    print(f"\nMode C2 |Tc_Z| >= 3.0 twins: {len(tc_cands)}")
    if len(tc_cands):
        cols = ["sobject_id_1", "sobject_id_2", "dist_pc", "sep_au", "dteff", "dfe_h", "tc_slope_per_1000k", "tc_z", "tc_n", "class_label"]
        print(tc_cands[cols].head(15).to_string(index=False))

    # Mode C3: Single-star quiet FGK dwarfs
    fgk_path = OUT / "quiet_fgk_dwarfs.parquet"
    if fgk_path.exists():
        fgk = pd.read_parquet(fgk_path)
        c3 = screen_single_fgk_outliers(fgk, min_feh=-0.5)
        c3.to_parquet(OUT / "mode_c3_fgk_scored.parquet", index=False)
        # Rank extreme multi-element exotic/r-process outliers (non-s-process!) & extreme single-element spikes
        exotic = c3[(c3["n_r_exotic_rich"] >= 2) & (c3["n_s_rich"] <= 1)].sort_values("max_heavy_z", ascending=False)
        s_rich = c3[c3["n_s_rich"] >= 3].sort_values("max_heavy_z", ascending=False)
        any_z7 = c3[c3["n_heavy_z7"] >= 2].sort_values("max_heavy_z", ascending=False)
        exotic.to_csv(OUT / "mode_c3_exotic_fgk.csv", index=False)
        s_rich.to_csv(OUT / "mode_c3_srich_fgk.csv", index=False)
        any_z7.to_csv(OUT / "mode_c3_multi_z7_fgk.csv", index=False)
        print(f"\n=== MODE C3: QUIET DISK FGK DWARFS ([Fe/H] >= -0.5) ===")
        print(f"Total quiet FGK dwarfs screened    : {len(c3):,}")
        print(f"Dwarf Ba/s-process rich (n_s >= 3) : {len(s_rich):,}")
        print(f"Non-s exotic/r-rich (n_r>=2,n_s<=1): {len(exotic):,}")
        print(f"Multi-element Z >= 7 (>=2 heavy)   : {len(any_z7):,}")
        if len(exotic):
            cols = ["sobject_id", "gaiadr3_source_id", "teff", "logg", "fe_h", "snr_px_ccd3", "vsini", "ruwe", "n_s_rich", "n_r_exotic_rich", "top_el", "max_heavy_z"]
            print(exotic[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "fetch-astrom":
        step_fetch_astrom()
    elif cmd == "match":
        step_match()
    elif cmd == "fetch-abund":
        step_fetch_abund()
    elif cmd == "fetch-fgk":
        step_fetch_fgk()
    elif cmd == "analyze":
        step_analyze()
    elif cmd == "all":
        step_fetch_astrom()
        step_match()
        step_fetch_abund()
        step_fetch_fgk()
        step_analyze()
    else:
        raise SystemExit(__doc__)
