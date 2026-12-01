"""Streaming APOGEE DR17 Near-IR (1.51–1.70 um, 1550 nm) High-Value Deep Survey.

Target tiers (prioritized & deduplicated):
  1. CONFIRMED_EXOPLANET : All NASA Exoplanet Archive confirmed hosts in APOGEE DR17 (nvisits>=3, snr>=30)
  2. GC_CORE             : Galactic Center core (|l|<=3, |b|<=1.5, nvisits>=3, snr>=50)
  3. INNER_GALAXY        : Inner Galactic Plane / Bulge (|l|<=15, |b|<=3, nvisits>=3, snr>=100)
  4. KEPLER_K2_DEEP      : High-cadence Kepler/K2 APOGEE fields (nvisits>=6, snr>=50)

Uses the hardened lasertomo.apogee engine (exact stellar-rest/topocentric wavelengths,
contrast/sharpness & comparison-visit telluric-dip vetoes, fiber count tracking).
Zero raw FITS files saved to disk.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from lasertomo.apogee import (
    analyze_apstar,
    fetch_apstar,
    inject_apogee_laser,
)
from lasertomo.tomography import eirp_to_tx_power_w


def build_unified_catalog(out_dir: Path) -> pd.DataFrame:
    exo = pd.read_parquet(out_dir / "exoplanet_hosts_apogee.parquet")
    gc = pd.read_parquet(out_dir / "galactic_center_apogee.parquet")
    kep = pd.read_parquet(out_dir / "kepler_deep_apogee.parquet")

    exo["apogee_id"] = exo["apogee_id"].astype(str).str.strip()
    exo = exo[exo["nvisits"] >= 3].copy()
    exo["sample_tag"] = "CONFIRMED_EXOPLANET"
    exo["tier_order"] = 1

    gc["apogee_id"] = gc["apogee_id"].astype(str).str.strip()
    gc["tier_order"] = np.where(gc["sample_tag"] == "GC_CORE", 2, 3)
    gc["hostname"] = ""
    gc["n_planets"] = 0
    gc["sy_dist_pc"] = np.nan

    kep["apogee_id"] = kep["apogee_id"].astype(str).str.strip()
    kep["tier_order"] = 4
    kep["hostname"] = ""
    kep["n_planets"] = 0
    kep["sy_dist_pc"] = np.nan

    cols = [
        "apogee_id", "telescope", "field", "ra", "dec", "glon", "glat", "snr", "nvisits",
        "rv_teff", "rv_logg", "vhelio_avg", "starflag", "gaiaedr3_parallax", "gaiaedr3_r_med_geo",
        "sample_tag", "tier_order", "hostname", "n_planets", "sy_dist_pc",
    ]
    comb = pd.concat([exo[cols], gc[cols], kep[cols]], ignore_index=True)
    # Keep highest-priority tier for each unique apogee_id
    comb = comb.sort_values(["tier_order", "nvisits", "snr"], ascending=[True, False, False]).drop_duplicates("apogee_id")

    # Best physical distance estimate (pc): sy_dist_pc > gaiaedr3_r_med_geo > 1000/parallax > 8200 pc (GC/bulge default)
    dist = np.full(len(comb), np.nan, dtype=np.float64)
    sy = pd.to_numeric(comb["sy_dist_pc"], errors="coerce").values
    rg = pd.to_numeric(comb["gaiaedr3_r_med_geo"], errors="coerce").values
    plx = pd.to_numeric(comb["gaiaedr3_parallax"], errors="coerce").values
    m_sy = np.isfinite(sy) & (sy > 0)
    dist[m_sy] = sy[m_sy]
    m_rg = (~np.isfinite(dist)) & np.isfinite(rg) & (rg > 0)
    dist[m_rg] = rg[m_rg]
    m_plx = (~np.isfinite(dist)) & np.isfinite(plx) & (plx > 0.08)
    dist[m_plx] = 1000.0 / plx[m_plx]
    # Dust-obscured GC / bulge giants without optical Gaia parallax -> nominal Galactic Center distance 8200 pc
    dist = np.where(np.isfinite(dist), dist, 8200.0)
    comb["dist_pc"] = dist

    # Note overlap with Track 1 nearby (d<=150 pc) sweep
    nearby_done_path = Path("outputs/apogee/done_ids.txt")
    nearby_done = set()
    if nearby_done_path.exists():
        nearby_done = {x.strip() for x in nearby_done_path.read_text().splitlines() if x.strip()}
    comb["in_track1_nearby"] = comb["apogee_id"].isin(nearby_done)

    # Keep ALL CONFIRMED_EXOPLANET hosts (even if in Track 1, so they get the hardened pipeline!)
    # and all non-Track-1 stars from GC_CORE / INNER_GALAXY / KEPLER_K2_DEEP
    keep = (comb["sample_tag"] == "CONFIRMED_EXOPLANET") | (~comb["in_track1_nearby"])
    comb = comb[keep].sort_values(["tier_order", "nvisits", "snr"], ascending=[True, False, False]).reset_index(drop=True)
    comb.to_parquet(out_dir / "targets_deep.parquet", index=False)
    return comb


def run_deep_injection_calibration(targets: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Raw-flux injection-recovery calibration on Kepler exoplanet hosts and Galactic Center Core giants."""
    cal_path = out_dir / "apogee_deep_injection_calibration.csv"
    if cal_path.exists():
        return pd.read_csv(cal_path)

    print("[CAL] Running raw-flux injection-recovery across Kepler exoplanet hosts & Galactic Center Core stars...", flush=True)
    picks = []
    for tag, n_pick in [("CONFIRMED_EXOPLANET", 3), ("GC_CORE", 3)]:
        sub = targets[(targets["sample_tag"] == tag) & (targets["snr"] >= 100)].head(n_pick)
        picks.append(sub)
    cal_df = pd.concat(picks, ignore_index=True)

    rows = []
    for _, t in cal_df.iterrows():
        aid = str(t["apogee_id"]).strip()
        dist = float(t["dist_pc"])
        tag = str(t["sample_tag"])
        try:
            st = fetch_apstar(t["telescope"], t["field"], aid)
        except Exception as e:
            print(f"  [CAL] skip {aid}: {e}", flush=True)
            continue

        # Scale EIRP grid cleanly with dist^2: base flux ~ (5e17..1e20 W at 10 pc) * (d/10)^2
        base_eirp = 5e16 * (dist / 10.0) ** 2
        for w0 in (15505.0, 16205.0):
            for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
                eirp = base_eirp * mult
                tx10 = float(eirp_to_tx_power_w(eirp, w0, dish_m=10.0))
                st_s = inject_apogee_laser(st, wave_bary_A=w0, eirp_w=eirp, dist_pc=dist)
                sc, _ = analyze_apstar(st_s, dist_pc=dist, z_static_thresh=10.0, z_diff_thresh=10.0)
                s_hit = [c for c in sc if c["vet_pass"] and abs(c["wave_rest_A"] - w0) < 2.0]

                st_d = inject_apogee_laser(st, wave_bary_A=w0, eirp_w=eirp, dist_pc=dist, visit_indices=[0])
                _, dc = analyze_apstar(st_d, dist_pc=dist, z_static_thresh=10.0, z_diff_thresh=10.0)
                d_hit = [c for c in dc if c["vet_pass"] and c["visit_idx"] == 0 and abs(c["wave_rest_A"] - w0) < 2.0]

                rows.append(
                    {
                        "sample_tag": tag,
                        "hostname": str(t["hostname"]),
                        "apogee_id": aid,
                        "dist_pc": dist,
                        "n_visits": int(st["v_flux"].shape[0]),
                        "cat_snr": float(t["snr"]),
                        "wave_A": w0,
                        "eirp_inj_w": eirp,
                        "tx10m_inj_w": tx10,
                        "static_recovered": bool(len(s_hit) > 0),
                        "static_z": float(s_hit[0]["z_static"]) if s_hit else np.nan,
                        "diff_recovered": bool(len(d_hit) > 0),
                        "diff_z": float(d_hit[0]["z_diff"]) if d_hit else np.nan,
                    }
                )
        n_dr = sum(1 for r in rows if r["apogee_id"] == aid and r["diff_recovered"])
        n_sr = sum(1 for r in rows if r["apogee_id"] == aid and r["static_recovered"])
        print(f"  [CAL] {tag:19s} {aid} (d={dist:6.0f} pc, nv={st['v_flux'].shape[0]:2d}, SNR={t['snr']:5.0f}): static={n_sr}/10, diff={n_dr}/10", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(cal_path, index=False)
    return df_out


def process_one(row: dict) -> tuple[str, list[dict], list[dict], str | None]:
    aid = str(row["apogee_id"]).strip()
    try:
        st = fetch_apstar(row["telescope"], row["field"], aid, timeout=45)
        sc, dc = analyze_apstar(st, dist_pc=float(row["dist_pc"]), z_static_thresh=10.0, z_diff_thresh=10.0, max_per_mode=8)
        meta = {
            "sample_tag": row["sample_tag"],
            "hostname": row["hostname"],
            "n_planets": int(row["n_planets"]),
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "glon": float(row["glon"]),
            "glat": float(row["glat"]),
            "rv_teff": float(row["rv_teff"]) if pd.notna(row["rv_teff"]) else np.nan,
            "rv_logg": float(row["rv_logg"]) if pd.notna(row["rv_logg"]) else np.nan,
            "cat_snr": float(row["snr"]),
        }
        for c in sc:
            c.update(meta)
        for c in dc:
            c.update(meta)
        return aid, sc, dc, None
    except Exception as exc:  # noqa: BLE001
        return aid, [], [], str(exc)[:180]


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_hdr = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if write_hdr:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default="outputs/apogee_deep")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = build_unified_catalog(out_dir)
    print(f"=== APOGEE DR17 DEEP HIGH-VALUE TARGET CATALOG: {len(targets):,} UNIQUE STARS ({int(targets['nvisits'].sum()):,} VISITS) ===", flush=True)
    for tag, grp in targets.groupby("sample_tag", sort=False):
        print(f"  {tag:20s}: {len(grp):5,} stars | {int(grp['nvisits'].sum()):6,} visits | med dist={grp['dist_pc'].median():6.0f} pc | med SNR={grp['snr'].median():5.1f}", flush=True)

    run_deep_injection_calibration(targets, out_dir)

    done_path = out_dir / "done_ids.txt"
    done_ids = {x.strip() for x in done_path.read_text().splitlines() if x.strip()} if done_path.exists() else set()
    todo = targets[~targets["apogee_id"].isin(done_ids)].reset_index(drop=True)
    print(f"\n[SWEEP] Starting streaming sweep: {len(todo):,} remaining ({len(done_ids):,} already done), workers={args.workers}", flush=True)

    s_csv = out_dir / "apogee_deep_static_candidates.csv"
    d_csv = out_dir / "apogee_deep_diff_candidates.csv"
    e_csv = out_dir / "errors.csv"

    t0 = time.time()
    n_ok = 0
    n_err = 0
    s_buf: list[dict] = []
    d_buf: list[dict] = []
    e_buf: list[dict] = []
    done_buf: list[str] = []
    n_s_pass = 0
    n_d_pass = 0

    def _flush() -> None:
        nonlocal s_buf, d_buf, e_buf, done_buf
        _append_csv(s_csv, s_buf)
        _append_csv(d_csv, d_buf)
        _append_csv(e_csv, e_buf)
        if done_buf:
            with done_path.open("a") as fh:
                for x in done_buf:
                    fh.write(x + "\n")
        s_buf, d_buf, e_buf, done_buf = [], [], [], []

    recs = todo.to_dict("records")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, r) for r in recs]
        for k, fut in enumerate(as_completed(futs), start=1):
            aid, sc, dc, err = fut.result()
            if err is not None:
                n_err += 1
                e_buf.append({"apogee_id": aid, "error": err})
            else:
                n_ok += 1
                done_buf.append(aid)
                s_buf.extend(sc)
                d_buf.extend(dc)
                n_s_pass += sum(1 for c in sc if c["vet_pass"])
                n_d_pass += sum(1 for c in dc if c["vet_pass"])

            if k % 250 == 0 or k == len(recs):
                _flush()
                dt = time.time() - t0
                rate = k / max(dt / 60.0, 1e-6)
                eta = (len(recs) - k) / max(rate, 1e-6)
                print(
                    f"  [{k:5d}/{len(recs):5d}] ok={n_ok:5d} err={n_err:3d} | "
                    f"M1_pass={n_s_pass:4d} M2_pass={n_d_pass:4d} | "
                    f"{rate:5.1f} stars/min | ETA {eta:4.1f} min",
                    flush=True,
                )

    print(f"\n[DONE] Deep sweep finished in {(time.time() - t0)/60.0:.1f} min: ok={n_ok}, err={n_err}, M1_pass={n_s_pass}, M2_pass={n_d_pass}", flush=True)


if __name__ == "__main__":
    main()
