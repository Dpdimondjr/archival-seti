"""Full 360-degree phase + period-uncertainty closure scan for Barnard's Star (4 planets) & Ross 128 b."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from lasertomo.ingest import ingest_target, load_cube
from lasertomo.orbit import unit_orbital_velocity
from lasertomo.residuals import build_residuals
from lasertomo.tomography import empirical_null_max_z, scan_kp_lambda

TARGETS = [
    {
        "hostname": "Barnard's star",
        "ra": 269.448503,
        "dec": 4.739420,
        "dist_pc": 1.82655,
        # Exact ESPRESSO periods (Gonzalez Hernandez et al. 2024 / Basant et al. 2025) +- 2*sigma_P
        # Use max 120 epochs spanning ~2.5 yr highest-density ESPRESSO window to keep phase coherence tight!
        "planets": [
            ("Barnard b", 3.1542, 0.0004, 82.0),
            ("Barnard c", 4.1244, 0.0006, 76.0),
            ("Barnard d", 2.3402, 0.0003, 90.0),
            ("Barnard e", 6.7392, 0.0030, 66.0),
        ],
    },
    {
        "hostname": "Ross 128",
        "ra": 176.937688,
        "dec": 0.799120,
        "dist_pc": 3.37454,
        "planets": [
            ("Ross 128 b", 9.8658, 0.0070, 58.0),
        ],
    },
]


def main() -> None:
    cache_dir = Path("outputs/cache")
    out_dir = Path("outputs/survey/ephemeris_closure")
    out_dir.mkdir(parents=True, exist_ok=True)
    phases = np.linspace(0.0, 1.0, 16, endpoint=False)
    all_rows = []
    all_summary = []

    for tgt in TARGETS:
        host = tgt["hostname"]
        t0 = time.time()
        cube_path = ingest_target(
            hostname=host,
            ra_deg=tgt["ra"],
            dec_deg=tgt["dec"],
            out_dir=cache_dir,
            collection="ESPRESSO",
            radius_arcsec=120.0,
            max_epochs=100,
            min_snr=15.0,
            workers=6,
        )
        meta_path = cube_path.with_name(cube_path.name.replace("_cube.npz", "_meta.csv"))
        try:
            data, meta = load_cube(cache_dir, host, collection="ESPRESSO")
            bjd = meta["bjd"].to_numpy(dtype=np.float64)
            berv = meta["berv_kms"].to_numpy(dtype=np.float64)
            raw_catg = meta["raw_catg"].to_numpy()
            sys_rv = float(np.nanmedian(meta["ccf_rv_kms"]))
            t_mid = float(np.median(bjd))

            cube = build_residuals(
                wave=data["wave"],
                flux=data["flux"],
                err=data["err"],
                good=data["good"],
                bjd=bjd,
                berv_kms=berv,
                dv_kms=float(data["dv_kms"]),
                spec_res=140000.0,
                mask_telluric_o2=True,
            )
            print(f"\n=== {host} ({data['flux'].shape}, baseline={bjd.max()-bjd.min():.1f} d) ===", flush=True)

            for pl_name, p0, perr, kp_max in tgt["planets"]:
                # Choose period step so max phase drift across half-baseline is <= 20 deg
                half_span = 0.5 * (bjd.max() - bjd.min())
                dp_step = (20.0 / 360.0) * (p0**2) / max(half_span, 1.0)
                n_half = min(3, max(1, int(np.ceil(2.0 * perr / max(dp_step, 1e-6)))))
                p_grid = p0 + np.linspace(-2.0 * perr, 2.0 * perr, 2 * n_half + 1)
                kp_grid = np.arange(0.0, kp_max + 0.1, 2.0)

                u_null = unit_orbital_velocity(bjd, period_d=p0, t_tran=t_mid, ecc=0.0)
                null_max = empirical_null_max_z(cube, u_null, kp_grid, kp_min_orbit=6.0, n_trials=6, seed=101)
                null_hi = float(np.max(null_max))

                best_z = -np.inf
                best_vet_z = -np.inf
                n_vet = 0
                for pv in p_grid:
                    for ph in phases:
                        u_orb = unit_orbital_velocity(bjd, period_d=float(pv), t_tran=t_mid, ecc=0.0, phase_offset=float(ph))
                        res = scan_kp_lambda(
                            cube=cube, u_orb=u_orb, kp_grid=kp_grid, dist_pc=tgt["dist_pc"],
                            sys_rv_kms=sys_rv, z_thresh=max(6.5, null_hi - 0.5), kp_min_orbit=6.0,
                            max_candidates=10, raw_catg=raw_catg,
                        )
                        mz = float(np.max(res.max_z_per_kp[kp_grid >= 6.0]))
                        if mz > best_z:
                            best_z = mz
                        if len(res.candidates) > 0:
                            vet = res.candidates[res.candidates["vet_pass"]].copy()
                            if len(vet) > 0:
                                n_vet += len(vet)
                                best_vet_z = max(best_vet_z, float(vet["z_cal"].max()))
                                vet.insert(0, "hostname", host)
                                vet.insert(1, "planet", pl_name)
                                vet.insert(2, "period_d", float(pv))
                                vet.insert(3, "phase_offset", float(ph))
                                vet["null_max_z"] = null_hi
                                vet["z_above_null_max"] = vet["z_cal"] - null_hi
                                all_rows.append(vet)

                print(
                    f"  {pl_name:12s} ({len(p_grid)}P x 16ph = {len(p_grid)*16:3d} cells): "
                    f"global_max={best_z:5.2f}σ vs null_max={null_hi:5.2f}σ | vet_cands={n_vet} (best_vet={best_vet_z:.2f})",
                    flush=True,
                )
                all_summary.append(
                    {
                        "hostname": host,
                        "planet": pl_name,
                        "n_cells": len(p_grid) * 16,
                        "global_max_z": best_z,
                        "null_max_z": null_hi,
                        "z_excess": best_z - null_hi,
                        "n_vet": n_vet,
                        "best_vet_z": best_vet_z if np.isfinite(best_vet_z) else np.nan,
                    }
                )
            print(f"  Finished {host} in {time.time() - t0:.1f}s", flush=True)
        finally:
            for p in (cube_path, meta_path):
                if p.exists():
                    p.unlink()

    pd.DataFrame(all_summary).to_csv(out_dir / "rv_hz_360_summary.csv", index=False)
    if all_rows:
        cdf = pd.concat(all_rows, ignore_index=True).sort_values("z_above_null_max", ascending=False)
        cdf.to_csv(out_dir / "rv_hz_360_candidates.csv", index=False)
        known = [3934.0, 3969.0, 4102.0, 4341.0, 4472.0, 4862.0, 5876.5, 5890.5, 5896.5, 6563.5]
        edges = [(6270.0, 6327.0), (6859.0, 6950.0), (7585.0, 7705.0)]
        bad = cdf["wave_star_rest_A"].apply(lambda w: any(abs(w - k) < 2.2 for k in known)) | \
              cdf["wave_bary_A"].apply(lambda w: (w > 7880.0) or (w < 3800.0) or any(lo <= w <= hi for lo, hi in edges))
        clean = cdf[~bad]
        print(f"\nClean 360-deg survivors on Barnard's Star + Ross 128: {len(clean)}")
        if len(clean):
            cols = ["planet", "period_d", "phase_offset", "wave_bary_A", "kp_kms", "z_cal", "null_max_z", "z_above_null_max", "z_loo1", "fit_fwhm_kms", "tx10m_w"]
            print(clean[cols].head(15).to_string(index=False))
    else:
        print("\nZero vetted candidates across all 360-deg + +-2sig_P cells on Barnard's Star + Ross 128!")


if __name__ == "__main__":
    main()
