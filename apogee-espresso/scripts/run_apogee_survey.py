"""High-throughput streaming SDSS APOGEE DR17 Near-IR (1.51–1.70 um) laser SETI survey.

Streams `apStar`/`asStar` FITS files directly in memory (zero raw FITS saved to disk!),
runs both Mode 1 (multi-visit persistent barycentric lasers) and Mode 2 (differential
variable/orbiting/intermittent lasers), calibrates sensitivity via raw-flux injection-recovery,
and checkpoints progress atomically every batch so it runs cleanly for hours unattended.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import pandas as pd

from lasertomo.apogee import analyze_apstar, fetch_apstar, inject_apogee_laser, query_apogee_targets

MIN_FREE_GB = 2.0


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)


def _process_one(row: dict) -> tuple[str, list[dict], list[dict], str | None]:
    aid = str(row["apogee_id"]).strip()
    try:
        star = fetch_apstar(row["telescope"], row["field"], aid, timeout=45)
        s_cands, d_cands = analyze_apstar(star, dist_pc=float(row["dist_pc"]), z_static_thresh=10.0, z_diff_thresh=10.0)
        # Attach stellar metadata to candidates
        for c in s_cands + d_cands:
            c["ra"] = float(row["ra"])
            c["dec"] = float(row["dec"])
            c["rv_teff"] = float(row["rv_teff"]) if pd.notna(row["rv_teff"]) else np.nan
            c["rv_logg"] = float(row["rv_logg"]) if pd.notna(row["rv_logg"]) else np.nan
            c["cat_snr"] = float(row["snr"])
        return aid, s_cands, d_cands, None
    except Exception as exc:  # noqa: BLE001
        return aid, [], [], str(exc)


def run_apogee_injection_calibration(targets: pd.DataFrame, out_dir: Path) -> None:
    """Run end-to-end raw-flux near-IR laser injection-recovery on 6 representative real APOGEE stars."""
    cal_path = out_dir / "apogee_injection_calibration.csv"
    if cal_path.exists():
        return
    sample = targets.head(6)
    rows: list[dict] = []
    print("=== Running end-to-end raw-flux APOGEE DR17 injection-recovery (6 nearby stars) ===", flush=True)
    for _, r in sample.iterrows():
        aid = str(r["apogee_id"]).strip()
        dist_pc = float(r["dist_pc"])
        try:
            star = fetch_apstar(r["telescope"], r["field"], aid, timeout=45)
        except Exception as exc:  # noqa: BLE001
            print(f"  [inj skip] {aid}: {exc}", flush=True)
            continue
        # Test 1550 nm (15500 A) and 1620 nm (16200 A) across scaled EIRP grid
        scale_d2 = (dist_pc / 15.0) ** 2
        for w0 in [15505.0, 16205.0]:
            for base_eirp in [1e19, 5e19, 2e20, 1e21, 5e21]:
                eirp_w = base_eirp * scale_d2
                # Mode 1 persistent + Mode 2 intermittent (visit 0)
                st_p = inject_apogee_laser(star, wave_bary_A=w0, eirp_w=eirp_w, dist_pc=dist_pc)
                sc, _ = analyze_apstar(st_p, dist_pc=dist_pc, z_static_thresh=8.0, z_diff_thresh=10.0)
                hit_s = [c for c in sc if abs(c["wave_bary_A"] - w0) < 2.0 and c["vet_pass"]]

                st_d = inject_apogee_laser(star, wave_bary_A=w0, eirp_w=eirp_w, dist_pc=dist_pc, visit_indices=[0])
                _, dc = analyze_apstar(st_d, dist_pc=dist_pc, z_static_thresh=10.0, z_diff_thresh=8.0)
                hit_d = [c for c in dc if abs(c["wave_bary_A"] - w0) < 2.0 and c["visit_idx"] == 0 and c["vet_pass"]]

                from lasertomo.tomography import eirp_to_tx_power_w
                rows.append(
                    {
                        "apogee_id": aid,
                        "dist_pc": dist_pc,
                        "n_visits": int(r["nvisits"]),
                        "cat_snr": float(r["snr"]),
                        "wave_A": w0,
                        "eirp_inj_w": eirp_w,
                        "tx10m_inj_w": float(eirp_to_tx_power_w(eirp_w, w0, dish_m=10.0)),
                        "static_recovered": len(hit_s) > 0,
                        "static_z": hit_s[0]["z_static"] if hit_s else np.nan,
                        "diff_recovered": len(hit_d) > 0,
                        "diff_z": hit_d[0]["z_diff"] if hit_d else np.nan,
                    }
                )
    df_cal = pd.DataFrame(rows)
    df_cal.to_csv(cal_path, index=False)
    print(f"Saved {len(df_cal)} APOGEE injection-recovery calibrations to {cal_path}", flush=True)
    if len(df_cal):
        rec = df_cal[df_cal["diff_recovered"]].groupby(["apogee_id", "dist_pc", "n_visits"], as_index=False)["tx10m_inj_w"].min()
        print("Min 10m near-IR laser power (Watts) recovered in Mode 2 differential:", flush=True)
        print(rec.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run streaming SDSS APOGEE DR17 Near-IR laser survey.")
    parser.add_argument("--min-plx", type=float, default=5.0, help="Min Gaia parallax in mas (5.0 = 200 pc)")
    parser.add_argument("--min-visits", type=int, default=3)
    parser.add_argument("--min-snr", type=float, default=50.0)
    parser.add_argument("--max-stars", type=int, default=15000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path("outputs/apogee")
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_path = out_dir / "targets.parquet"
    done_path = out_dir / "done_ids.txt"
    err_path = out_dir / "errors.csv"

    if cat_path.exists():
        targets = pd.read_parquet(cat_path)
    else:
        print(f"Querying SDSS APOGEE DR17 (plx>={args.min_plx} mas, nvisits>={args.min_visits}, snr>={args.min_snr})...", flush=True)
        targets = query_apogee_targets(
            min_parallax_mas=args.min_plx,
            min_visits=args.min_visits,
            min_snr=args.min_snr,
            limit=args.max_stars,
        )
        # Deduplicate same star observed across fields (keep highest SNR)
        targets = targets.sort_values(["gaiaedr3_parallax", "snr"], ascending=[False, False]).drop_duplicates("apogee_id").reset_index(drop=True)
        targets.to_parquet(cat_path, index=False)
    print(f"APOGEE target catalog ready: {len(targets)} unique stars (d={targets['dist_pc'].min():.1f}–{targets['dist_pc'].max():.1f} pc)", flush=True)

    run_apogee_injection_calibration(targets, out_dir)

    done_ids: set[str] = set()
    if done_path.exists():
        done_ids = {ln.strip() for ln in done_path.read_text().splitlines() if ln.strip()}

    todo = targets[~targets["apogee_id"].astype(str).str.strip().isin(done_ids)].reset_index(drop=True)
    print(f"Starting streaming sweep: {len(todo)} remaining stars ({len(done_ids)} already done, {args.workers} threads)...", flush=True)

    t_start = time.time()
    n_done_session = 0
    n_err_session = 0
    n_static_vet = 0
    n_diff_vet = 0

    for b_start in range(0, len(todo), args.batch_size):
        free_gb = shutil.disk_usage(out_dir).free / (1024.0**3)
        if free_gb < MIN_FREE_GB:
            print(f"[STOP] Free disk {free_gb:.2f} GB < {MIN_FREE_GB} GB.", flush=True)
            break

        batch = todo.iloc[b_start : b_start + args.batch_size].to_dict(orient="records")
        s_batch: list[dict] = []
        d_batch: list[dict] = []
        e_batch: list[dict] = []
        done_batch: list[str] = []

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_process_one, r) for r in batch]
            for fut in as_completed(futs):
                aid, sc, dc, err_msg = fut.result()
                if err_msg is None:
                    s_batch.extend(sc)
                    d_batch.extend(dc)
                    done_batch.append(aid)
                    n_done_session += 1
                    n_static_vet += sum(1 for c in sc if c["vet_pass"])
                    n_diff_vet += sum(1 for c in dc if c["vet_pass"])
                else:
                    e_batch.append({"apogee_id": aid, "error": err_msg[:300]})
                    n_err_session += 1

        _append_csv(out_dir / "apogee_static_candidates.csv", s_batch)
        _append_csv(out_dir / "apogee_diff_candidates.csv", d_batch)
        _append_csv(err_path, e_batch)
        if done_batch:
            with done_path.open("a") as fh:
                for aid in done_batch:
                    fh.write(aid + "\n")

        elapsed = time.time() - t_start
        rate = n_done_session / max(elapsed, 1.0)
        tot_done = len(done_ids) + n_done_session
        print(
            f"[APOGEE] {tot_done}/{len(targets)} stars done ({rate:.1f} stars/s) | "
            f"vet_pass: static={n_static_vet}, diff={n_diff_vet} | errs={n_err_session} | free={free_gb:.1f} GB",
            flush=True,
        )

    print(f"\n=== APOGEE NEAR-IR SWEEP COMPLETE ({n_done_session} stars in {(time.time()-t_start)/60:.1f} min) ===", flush=True)


if __name__ == "__main__":
    main()
