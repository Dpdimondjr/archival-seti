"""Full 360-degree phase + period-uncertainty scan on cached Proxima Centauri ESPRESSO cube."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from lasertomo.ingest import load_cube
from lasertomo.orbit import unit_orbital_velocity
from lasertomo.residuals import build_residuals
from lasertomo.tomography import empirical_null_max_z, scan_kp_lambda

PROXIMA_DIST_PC = 1.30119


def main() -> None:
    cache_dir = Path("outputs/cache")
    out_dir = Path("outputs/survey/ephemeris_closure")
    out_dir.mkdir(parents=True, exist_ok=True)

    data, meta = load_cube(cache_dir, "Proxima Cen", collection="ESPRESSO")
    wave = data["wave"]
    flux = data["flux"]
    err = data["err"]
    good = data["good"]
    dv_kms = float(data["dv_kms"])
    bjd = meta["bjd"].to_numpy(dtype=np.float64)
    berv = meta["berv_kms"].to_numpy(dtype=np.float64)
    raw_catg = meta["raw_catg"].to_numpy()
    sys_rv = float(np.nanmedian(meta["ccf_rv_kms"]))

    # Verify Proxima b RV phase directly from ESPRESSO CCF RV headers!
    t_mid = float(np.median(bjd))
    print(f"Loaded Proxima Cen ({flux.shape}), BJD=[{bjd.min():.1f}, {bjd.max():.1f}], mid={t_mid:.1f}", flush=True)

    t0 = time.time()
    cube = build_residuals(
        wave=wave, flux=flux, err=err, good=good, bjd=bjd, berv_kms=berv,
        dv_kms=dv_kms, spec_res=140000.0, mask_telluric_o2=True,
    )
    print(f"Built residual cube in {time.time() - t0:.1f}s", flush=True)

    # Scan Proxima Cen b (P = 11.18465 +- 0.00053 d -> +-2sig = +-0.0011 d)
    # and Proxima Cen d (P = 5.12338 +- 0.00035 d -> +-2sig = +-0.0007 d)
    # Using t_mid as reference epoch so phase_offset cleanly spans all 360 deg (12 steps over [0, 0.5)
    # + Kp > 0 vs -Kp covers full circle every 15 deg, max residual velocity shift <= 0.13*Kp!).
    # Better: 16 steps over [0, 1.0) = 22.5 deg steps with Kp > 0 covering both signs explicitly.
    configs = [
        ("Proxima Cen b", [11.1836, 11.18465, 11.1857], np.arange(0.0, 52.0, 2.0)),
        ("Proxima Cen d", [5.12268, 5.12338, 5.12408], np.arange(0.0, 66.0, 2.0)),
    ]
    phases = np.linspace(0.0, 1.0, 16, endpoint=False)

    all_cands = []
    for name, p_grid, kp_grid in configs:
        print(f"\n=== Full 360-deg + +-2sig_P scan: {name} ({len(p_grid)} periods x {len(phases)} phases) ===", flush=True)
        u_null = unit_orbital_velocity(bjd, period_d=p_grid[1], t_tran=t_mid, ecc=0.0)
        null_max = empirical_null_max_z(cube, u_null, kp_grid, kp_min_orbit=6.0, n_trials=8, seed=101)
        null_hi = float(np.max(null_max))
        print(f"  Empirical null max-Z (8 trials, Kp>=6): med={np.median(null_max):.2f}σ, max={null_hi:.2f}σ", flush=True)

        best_z = -np.inf
        best_info = None
        for p_val in p_grid:
            for ph in phases:
                u_orb = unit_orbital_velocity(bjd, period_d=p_val, t_tran=t_mid, ecc=0.0, phase_offset=float(ph))
                res = scan_kp_lambda(
                    cube=cube, u_orb=u_orb, kp_grid=kp_grid, dist_pc=PROXIMA_DIST_PC,
                    sys_rv_kms=sys_rv, z_thresh=6.5, kp_min_orbit=6.0, max_candidates=15, raw_catg=raw_catg,
                )
                m_z = float(np.max(res.max_z_per_kp[kp_grid >= 6.0]))
                if m_z > best_z:
                    best_z = m_z
                    best_info = (p_val, ph)
                if len(res.candidates) > 0:
                    vet = res.candidates[res.candidates["vet_pass"]].copy()
                    if len(vet) > 0:
                        vet.insert(0, "planet", name)
                        vet.insert(1, "period_d", p_val)
                        vet.insert(2, "phase_offset", ph)
                        vet["null_max_z"] = null_hi
                        vet["z_above_null_max"] = vet["z_cal"] - null_hi
                        all_cands.append(vet)
        print(f"  Global max Z across all {len(p_grid)*len(phases)} (P, phase) cells: {best_z:.2f}σ at {best_info} (null_max={null_hi:.2f}σ)", flush=True)

    if all_cands:
        cdf = pd.concat(all_cands, ignore_index=True).sort_values("z_above_null_max", ascending=False)
        cdf.to_csv(out_dir / "proxima_360deg_candidates.csv", index=False)
        # Filter chromospheric & O2 edges
        known = [3934.0, 3969.0, 4102.0, 4341.0, 4472.0, 4862.0, 5876.5, 5890.5, 5896.5, 6563.5]
        edges = [(6270.0, 6327.0), (6859.0, 6950.0), (7585.0, 7705.0)]
        bad = cdf["wave_star_rest_A"].apply(lambda w: any(abs(w - k) < 2.2 for k in known)) | \
              cdf["wave_bary_A"].apply(lambda w: (w > 7880.0) or (w < 3800.0) or any(lo <= w <= hi for lo, hi in edges))
        clean = cdf[~bad]
        print(f"\nClean vetted survivors across ALL 360-deg + +-2sig_P cells: {len(clean)} (total vet={len(cdf)})")
        if len(clean):
            cols = ["planet", "period_d", "phase_offset", "wave_bary_A", "kp_kms", "z_cal", "null_max_z", "z_above_null_max", "z_loo1", "z_kp0", "z_neg_kp", "fit_fwhm_kms", "tx10m_w"]
            print(clean[cols].head(15).to_string(index=False))
    else:
        print("\nZero vetted candidates >= 6.5σ across the entire 360-deg + +-2sig_P grid!")


if __name__ == "__main__":
    main()
