"""Autonomous, checkpointed, disk-safe 8-10 hour ESPRESSO + HARPS laser technosignature survey.

Runs two phases automatically:
  Phase 1: Complete ESO ESPRESSO nearby-exoplanet survey (all confirmed exoplanet hosts <= 100 pc
           with >= 10 public ESPRESSO spectra, prioritized by distance + transiting status).
  Phase 2: ESO HARPS nearby-exoplanet survey (top ~80 nearest exoplanet hosts <= 50 pc with >= 25
           public HARPS spectra, providing independent cross-instrument coverage & new HZ worlds).

For every host, executes 3 complementary laser searches:
  Mode A: Planetary-orbit Kp-lambda0 tomography for every confirmed planet (with empirical
          time-scrambled null calibration + 2D phase scan when T0 is unknown).
  Mode B: Deep stacked static barycentric master spectrum search (Kp = 0).
  Mode C: Intermittent / pulsed single-epoch LSF-matched transient search.
Plus targeted end-to-end raw-flux injection-recovery on key high-priority hosts.

Disk hygiene: raw .npz cubes are deleted immediately after each host finishes so total disk
footprint stays < 500 MB across the entire overnight run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lasertomo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lasertomo.eso import query_all_public_summary
from lasertomo.exoplanets import query_exoplanets
from lasertomo.extra_searches import search_intermittent_transients, search_static_master
from lasertomo.ingest import ingest_target, load_cube
from lasertomo.inject import run_injection_recovery
from lasertomo.orbit import unit_orbital_velocity
from lasertomo.residuals import build_residuals
from lasertomo.tomography import empirical_null_max_z, scan_kp_lambda

MIN_FREE_GB = 1.5
MAX_EPOCHS_PER_HOST = 150  # caps memory & runtime on ultra-dense hosts while keeping >12x stacking gain


def _free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024.0**3)


def _append_csv(path: Path, df: pd.DataFrame) -> None:
    if len(df) == 0:
        return
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)


def _load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text()))
    except Exception:  # noqa: BLE001
        return set()


def _save_done(path: Path, done: set[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(done), indent=2))
    tmp.replace(path)


def _match_hosts_to_collection(planets: pd.DataFrame, spec_df: pd.DataFrame, max_sep_arcsec: float = 90.0) -> pd.DataFrame:
    """Fast unit-sphere KD-tree cross-match (no astropy config dependency)."""
    from scipy.spatial import cKDTree

    hosts = (
        planets.sort_values("sy_dist")
        .groupby("hostname", as_index=False)
        .agg(
            ra=("ra", "first"),
            dec=("dec", "first"),
            sy_dist=("sy_dist", "first"),
            sy_vmag=("sy_vmag", "first"),
            st_teff=("st_teff", "first"),
            st_mass=("st_mass", "first"),
            st_radv=("st_radv", "first"),
            n_planets=("pl_name", "count"),
            any_transiting=("tran_flag", "max"),
        )
    )

    def to_xyz(ra_d: np.ndarray, dec_d: np.ndarray) -> np.ndarray:
        ra = np.deg2rad(ra_d)
        dec = np.deg2rad(dec_d)
        return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    h_xyz = to_xyz(hosts["ra"].to_numpy(), hosts["dec"].to_numpy())
    s_xyz = to_xyz(spec_df["s_ra"].to_numpy(), spec_df["s_dec"].to_numpy())
    tree = cKDTree(h_xyz)
    max_chord = 2.0 * np.sin(0.5 * np.deg2rad(max_sep_arcsec / 3600.0))
    dist_chord, idx = tree.query(s_xyz, distance_upper_bound=max_chord)
    ok = np.isfinite(dist_chord) & (idx < len(hosts))

    matched = spec_df.loc[ok].copy()
    matched["hostname"] = hosts["hostname"].to_numpy()[idx[ok]]
    summary = (
        matched.groupby("hostname", as_index=False)
        .agg(
            n_spectra=("dp_id", "count"),
            median_snr=("snr", "median"),
            baseline_days=("t_min", lambda s: float(s.max() - s.min())),
        )
        .merge(hosts, on="hostname", how="left")
    )
    return summary


def _plot_vetted_candidate(
    plot_dir: Path,
    collection: str,
    planet_name: str,
    row: pd.Series,
    cube,
    u_orb: np.ndarray,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    slug = f"{collection.lower()}_{planet_name.lower().replace(' ', '_').replace('/', '_')}_w{row['wave_bary_A']:.2f}_kp{row['kp_kms']:.0f}"
    p0 = int(row["p0"])
    kp = float(row["kp_kms"])
    shifts = (kp * u_orb) / cube.dv_kms
    half = 20
    dp = np.arange(-half, half + 1)
    n_ep = cube.resid.shape[0]
    n_pix = cube.resid.shape[1]

    trail = np.zeros((n_ep, len(dp)), dtype=np.float32)
    prof_n = np.zeros(len(dp), dtype=np.float64)
    prof_d = np.zeros(len(dp), dtype=np.float64)
    for i in range(n_ep):
        idx = np.round(p0 + float(shifts[i])).astype(int) + dp
        ok = (idx >= 0) & (idx < n_pix)
        cidx = np.clip(idx, 0, n_pix - 1)
        w = cube.inv_var[i, cidx]
        r = cube.resid[i, cidx]
        sig = np.where(w > 0, 1.0 / np.sqrt(np.maximum(w, 1e-30)), np.inf)
        trail[i, ok] = np.where(np.isfinite(sig[ok]), r[ok] / sig[ok], 0.0)
        prof_n[ok] += w[ok] * r[ok]
        prof_d[ok] += w[ok]

    v_kms = dp * cube.dv_kms
    prof = np.where(prof_d > 0, prof_n / np.maximum(prof_d, 1e-30), 0.0)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.8))
    ax0.step(v_kms, prof, where="mid", color="#2650c2", lw=1.4)
    ax0.axvline(0.0, color="#a8382a", ls="--", lw=1.0)
    ax0.set_title(
        f"[{collection}] {planet_name} λ={row['wave_bary_A']:.3f} Å | Kp={kp:.1f} km/s\n"
        f"Z={row['z_cal']:.2f}σ (LOO1={row['z_loo1']:.2f}, Kp0={row['z_kp0']:.1f}, -Kp={row['z_neg_kp']:.1f}) "
        f"FWHM={row['fit_fwhm_kms']:.2f} km/s",
        fontsize=9,
    )
    ax0.set_xlabel("Velocity offset in planet frame (km/s)")
    ax0.set_ylabel("Stacked residual flux")
    ax0.grid(alpha=0.25)

    order = np.argsort(u_orb)
    im = ax1.imshow(
        trail[order],
        aspect="auto",
        origin="lower",
        extent=[v_kms[0], v_kms[-1], 0, n_ep],
        vmin=-3.0,
        vmax=3.0,
        cmap="coolwarm",
    )
    ax1.axvline(0.0, color="black", ls="--", lw=0.9)
    ax1.set_title(f"Per-epoch Z trail ({n_ep} epochs sorted by u_orb)", fontsize=9)
    ax1.set_xlabel("Velocity offset (km/s)")
    ax1.set_ylabel("Epoch")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(plot_dir / f"{slug}.png", dpi=140)
    plt.close(fig)


def process_host(
    hostname: str,
    collection: str,
    host_planets: pd.DataFrame,
    survey_dir: Path,
    cache_dir: Path,
    run_injection: bool = False,
) -> None:
    t0 = time.time()
    ra = float(host_planets["ra"].iloc[0])
    dec = float(host_planets["dec"].iloc[0])
    dist_pc = float(host_planets["sy_dist"].iloc[0])
    cat_rv = host_planets["st_radv"].iloc[0]

    print(
        f"\n{'='*76}\n[{collection}] Host: {hostname} (d={dist_pc:.2f} pc, "
        f"planets={len(host_planets)}, free_disk={_free_disk_gb(survey_dir):.2f} GB)\n{'='*76}",
        flush=True,
    )

    cube_path = ingest_target(
        hostname=hostname,
        ra_deg=ra,
        dec_deg=dec,
        out_dir=cache_dir,
        collection=collection,
        radius_arcsec=120.0,
        max_epochs=MAX_EPOCHS_PER_HOST,
        min_snr=10.0,
        workers=6,
    )
    meta_path = cube_path.with_name(cube_path.name.replace("_cube.npz", "_meta.csv"))

    try:
        data, meta = load_cube(cache_dir, hostname, collection=collection)
        wave = data["wave"]
        flux = data["flux"]
        err = data["err"]
        good = data["good"]
        dv_kms = float(data["dv_kms"])
        bjd = meta["bjd"].to_numpy(dtype=np.float64)
        berv = meta["berv_kms"].to_numpy(dtype=np.float64)
        raw_catg = meta["raw_catg"].to_numpy()
        spec_res = float(np.nanmedian(meta["spec_res"]))
        if not np.isfinite(spec_res) or spec_res < 20000:
            spec_res = 140000.0 if collection == "ESPRESSO" else 115000.0

        ccf_rv_med = float(np.nanmedian(meta["ccf_rv_kms"])) if np.any(np.isfinite(meta["ccf_rv_kms"])) else np.nan
        sys_rv = ccf_rv_med if np.isfinite(ccf_rv_med) else (float(cat_rv) if np.isfinite(cat_rv) else 0.0)
        n_ep = flux.shape[0]
        baseline_d = float(bjd.max() - bjd.min())
        berv_span = float(berv.max() - berv.min())

        if n_ep < 8:
            print(f"  [skip] Only {n_ep} usable epochs (<8).", flush=True)
            return

        t_res = time.time()
        cube = build_residuals(
            wave=wave,
            flux=flux,
            err=err,
            good=good,
            bjd=bjd,
            berv_kms=berv,
            dv_kms=dv_kms,
            spec_res=spec_res,
            mask_telluric_o2=True,
        )
        print(
            f"  Residual cube built in {time.time() - t_res:.1f}s "
            f"(N_ep={n_ep}, baseline={baseline_d:.1f} d, BERV_span={berv_span:.1f} km/s, R={spec_res:.0f})",
            flush=True,
        )

        # --- Mode B: Static stacked master spectrum search (Kp = 0) ---
        static_df = search_static_master(cube, dist_pc=dist_pc, sys_rv_kms=sys_rv, z_thresh=10.0, max_candidates=20)
        if len(static_df) > 0:
            static_df.insert(0, "hostname", hostname)
            static_df.insert(1, "collection", collection)
            static_df.insert(2, "n_epochs", n_ep)
            static_df.insert(3, "dist_pc", dist_pc)
            _append_csv(survey_dir / "static_candidates.csv", static_df)
            n_spass = int(static_df["vet_pass"].sum())
            print(f"  [Mode B static] {len(static_df)} peaks >= 10σ | {n_spass} vetted survivors", flush=True)

        # --- Mode C: Intermittent / pulsed single-epoch LSF-matched transients ---
        trans_df = search_intermittent_transients(
            cube, dist_pc=dist_pc, sys_rv_kms=sys_rv, z_thresh=12.0, max_candidates=20
        )
        if len(trans_df) > 0:
            trans_df.insert(0, "hostname", hostname)
            trans_df.insert(1, "collection", collection)
            trans_df.insert(2, "n_epochs", n_ep)
            trans_df.insert(3, "dist_pc", dist_pc)
            _append_csv(survey_dir / "transient_candidates.csv", trans_df)
            n_tpass = int(trans_df["vet_pass"].sum())
            print(f"  [Mode C transient] {len(trans_df)} peaks >= 12σ | {n_tpass} vetted survivors", flush=True)

        # --- Mode A: Planetary-orbit Kp-lambda0 tomography for EVERY confirmed planet ---
        summary_rows: list[dict] = []
        for _, pl in host_planets.iterrows():
            pl_name = str(pl["pl_name"])
            period_d = float(pl["pl_orbper"])
            t_tran = float(pl["pl_tranmid"]) if pd.notna(pl["pl_tranmid"]) else None
            t_peri = float(pl["pl_orbtper"]) if pd.notna(pl["pl_orbtper"]) else None
            ecc = float(pl["pl_orbeccen"]) if pd.notna(pl["pl_orbeccen"]) else 0.0
            omega_s = float(pl["pl_orblper"]) if pd.notna(pl["pl_orblper"]) else 90.0
            k_max = float(pl["k_max_kms"]) if pd.notna(pl["k_max_kms"]) else 100.0
            kp_est = float(pl["kp_est_kms"]) if pd.notna(pl["kp_est_kms"]) else np.nan
            is_tran = int(pl["tran_flag"]) if pd.notna(pl["tran_flag"]) else 0

            # Skip ultra-long-period planets whose orbital velocity barely changes over the baseline
            if k_max < 6.0 or (baseline_d < 0.08 * period_d and period_d > 500.0):
                continue

            kp_top = min(220.0, max(12.0, np.ceil(k_max * 1.12)))
            kp_step = 1.0 if kp_top <= 90.0 else 2.0
            kp_grid = np.arange(0.0, kp_top + 0.1, kp_step)

            # If neither t_tran nor t_peri is known, scan 4 phase offsets (0, 0.125, 0.25, 0.375;
            # negative sign covers the other half since Kp>0 vs -Kp)
            phase_offsets = [0.0] if (t_tran is not None or t_peri is not None) else [0.0, 0.125, 0.25, 0.375]

            # Empirical scrambled-epoch null (shared per planet, 5 trials for speed)
            u_base = unit_orbital_velocity(
                bjd, period_d=period_d, t_tran=t_tran, t_peri=t_peri, ecc=ecc, omega_star_deg=omega_s
            )
            null_max = empirical_null_max_z(cube, u_base, kp_grid, kp_min_orbit=4.0, n_trials=5, seed=42)
            null_med = float(np.median(null_max))
            null_hi = float(np.max(null_max))

            best_obs_z = -np.inf
            best_vet_z = -np.inf
            total_cands = 0
            total_vet = 0

            for ph_off in phase_offsets:
                u_orb = unit_orbital_velocity(
                    bjd,
                    period_d=period_d,
                    t_tran=t_tran,
                    t_peri=t_peri,
                    ecc=ecc,
                    omega_star_deg=omega_s,
                    phase_offset=ph_off,
                )
                res = scan_kp_lambda(
                    cube=cube,
                    u_orb=u_orb,
                    kp_grid=kp_grid,
                    dist_pc=dist_pc,
                    sys_rv_kms=sys_rv,
                    z_thresh=5.8,
                    kp_min_orbit=4.0,
                    max_candidates=40,
                    raw_catg=raw_catg,
                )
                obs_max = float(np.max(res.max_z_per_kp[kp_grid >= 4.0]))
                best_obs_z = max(best_obs_z, obs_max)

                if len(res.candidates) > 0:
                    cdf = res.candidates.copy()
                    cdf.insert(0, "hostname", hostname)
                    cdf.insert(1, "planet", pl_name)
                    cdf.insert(2, "collection", collection)
                    cdf.insert(3, "dist_pc", dist_pc)
                    cdf.insert(4, "n_epochs", n_ep)
                    cdf.insert(5, "phase_offset", ph_off)
                    cdf["null_med_z"] = null_med
                    cdf["null_max_z"] = null_hi
                    cdf["z_above_null_max"] = cdf["z_cal"] - null_hi
                    cdf["is_transiting"] = is_tran
                    cdf["k_max_kms"] = k_max
                    cdf["kp_est_kms"] = kp_est
                    _append_csv(survey_dir / "orbit_candidates.csv", cdf)
                    total_cands += len(cdf)

                    vet_df = cdf[cdf["vet_pass"]]
                    total_vet += len(vet_df)
                    if len(vet_df) > 0:
                        best_vet_z = max(best_vet_z, float(vet_df["z_cal"].max()))
                        # Generate diagnostic trail plots for any vetted candidate exceeding empirical null or >= 6.5 sigma
                        interesting = vet_df[(vet_df["z_cal"] >= max(6.5, null_hi - 0.3))]
                        for _, crow in interesting.head(5).iterrows():
                            _plot_vetted_candidate(
                                survey_dir / "candidate_plots",
                                collection=collection,
                                planet_name=pl_name,
                                row=crow,
                                cube=cube,
                                u_orb=u_orb,
                            )

            summary_rows.append(
                {
                    "hostname": hostname,
                    "planet": pl_name,
                    "collection": collection,
                    "dist_pc": dist_pc,
                    "n_epochs": n_ep,
                    "baseline_days": baseline_d,
                    "berv_span_kms": berv_span,
                    "spec_res": spec_res,
                    "period_d": period_d,
                    "is_transiting": is_tran,
                    "k_max_kms": k_max,
                    "kp_est_kms": kp_est,
                    "n_phase_offsets": len(phase_offsets),
                    "obs_max_z": best_obs_z,
                    "null_med_z": null_med,
                    "null_max_z": null_hi,
                    "z_excess_above_null": best_obs_z - null_hi,
                    "n_cands_5p8": total_cands,
                    "n_vet_pass": total_vet,
                    "best_vet_z": best_vet_z if np.isfinite(best_vet_z) else np.nan,
                }
            )
            print(
                f"  [Mode A {pl_name:18s}] P={period_d:7.3f}d Kmax={k_max:5.1f} | "
                f"obs_max={best_obs_z:5.2f}σ null_max={null_hi:5.2f}σ "
                f"| cands={total_cands:2d} vet={total_vet:2d}",
                flush=True,
            )

        if summary_rows:
            _append_csv(survey_dir / "planet_summary.csv", pd.DataFrame(summary_rows))

        # --- Optional targeted physical injection-recovery on top-priority ESPRESSO hosts ---
        if run_injection and collection == "ESPRESSO" and len(summary_rows) > 0:
            pl0 = host_planets.iloc[0]
            p0_d = float(pl0["pl_orbper"])
            k0_max = float(pl0["k_max_kms"]) if pd.notna(pl0["k_max_kms"]) else 60.0
            u0 = unit_orbital_velocity(
                bjd,
                period_d=p0_d,
                t_tran=float(pl0["pl_tranmid"]) if pd.notna(pl0["pl_tranmid"]) else None,
                t_peri=float(pl0["pl_orbtper"]) if pd.notna(pl0["pl_orbtper"]) else None,
                ecc=float(pl0["pl_orbeccen"]) if pd.notna(pl0["pl_orbeccen"]) else 0.0,
                omega_star_deg=float(pl0["pl_orblper"]) if pd.notna(pl0["pl_orblper"]) else 90.0,
            )
            kp_inj = float(np.clip(0.6 * k0_max, 12.0, 60.0))
            kp_grid_inj = np.arange(0.0, min(140.0, max(20.0, np.ceil(k0_max * 1.1))), 2.0)
            # Scale EIRP grid with d^2 so we bracket the detection threshold cleanly for every star!
            scale_d2 = (dist_pc / 1.301) ** 2
            eirp_grid = [round(e * scale_d2, 3) for e in [1e15, 5e15, 2e16, 1e17]]
            inj_df = run_injection_recovery(
                wave=wave,
                flux=flux,
                err=err,
                good=good,
                bjd=bjd,
                berv_kms=berv,
                u_orb=u0,
                kp_grid=kp_grid_inj,
                dist_pc=dist_pc,
                sys_rv_kms=sys_rv,
                dv_kms=dv_kms,
                spec_res=spec_res,
                eirp_grid_w=eirp_grid,
                wave_bands_A=[4550.0, 5550.0, 6550.0, 7250.0],
                kp_inject_kms=kp_inj,
                z_detect=6.0,
                raw_catg=raw_catg,
            )
            inj_df.insert(0, "hostname", hostname)
            inj_df.insert(1, "planet", str(pl0["pl_name"]))
            inj_df.insert(2, "dist_pc", dist_pc)
            inj_df.insert(3, "n_epochs", n_ep)
            _append_csv(survey_dir / "injection_limits.csv", inj_df)
            print(f"  [Injection] Calibrated {len(inj_df)} injections for {hostname}", flush=True)

        print(f"  Completed {hostname} [{collection}] in {time.time() - t0:.1f}s", flush=True)

    finally:
        # Strict disk hygiene: delete raw cube after finishing host (keep Proxima ESPRESSO cache for quick re-inspection)
        keep_cube = (collection == "ESPRESSO" and hostname == "Proxima Cen")
        if not keep_cube:
            for p in (cube_path, meta_path):
                if p.exists():
                    p.unlink()


def main() -> None:
    survey_dir = Path("outputs/survey")
    cache_dir = Path("outputs/cache")
    survey_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    done_path = survey_dir / "done.json"
    err_log = survey_dir / "errors.log"
    done = _load_done(done_path)

    print("=== Building complete overnight target queue (ESPRESSO + HARPS) ===", flush=True)
    planets_100 = query_exoplanets(max_dist_pc=100.0)
    planets_100.to_parquet(survey_dir / "exoplanets_100pc.parquet", index=False)
    print(f"Confirmed planets <= 100 pc: {len(planets_100)} across {planets_100['hostname'].nunique()} hosts", flush=True)

    # Phase 1: Full public ESPRESSO inventory (no 20k cap!)
    esp_all = query_all_public_summary(collection="ESPRESSO", maxrec=100000)
    esp_hosts = _match_hosts_to_collection(planets_100, esp_all, max_sep_arcsec=90.0)
    esp_queue = esp_hosts[esp_hosts["n_spectra"] >= 10].copy()
    # Priority score: closest hosts & transiting rocky hosts first
    esp_queue["priority"] = esp_queue["sy_dist"] / (1.0 + 1.5 * esp_queue["any_transiting"])
    esp_queue = esp_queue.sort_values("priority").reset_index(drop=True)
    esp_queue.to_csv(survey_dir / "queue_espresso.csv", index=False)
    print(f"Phase 1 (ESPRESSO >= 10 epochs, <= 100 pc): {len(esp_queue)} hosts queued", flush=True)

    # Phase 2: Public HARPS inventory for nearby hosts <= 40 pc with >= 25 spectra
    harps_queue = pd.DataFrame()
    try:
        harps_all = query_all_public_summary(collection="HARPS", maxrec=350000)
        planets_40 = planets_100[planets_100["sy_dist"] <= 40.0].copy()
        harps_hosts = _match_hosts_to_collection(planets_40, harps_all, max_sep_arcsec=90.0)
        harps_queue = harps_hosts[harps_hosts["n_spectra"] >= 25].copy()
        harps_queue["priority"] = harps_queue["sy_dist"] / (1.0 + 1.5 * harps_queue["any_transiting"])
        harps_queue = harps_queue.sort_values("priority").head(100).reset_index(drop=True)
        harps_queue.to_csv(survey_dir / "queue_harps.csv", index=False)
        print(f"Phase 2 (HARPS >= 25 epochs, <= 40 pc): {len(harps_queue)} hosts queued", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not build HARPS Phase 2 queue ({exc}); continuing with ESPRESSO Phase 1.", flush=True)

    # Execute Phase 1 (ESPRESSO) then Phase 2 (HARPS)
    phases = [("ESPRESSO", esp_queue), ("HARPS", harps_queue)]
    for collection, qdf in phases:
        if len(qdf) == 0:
            continue
        print(f"\n>>> Starting Phase: {collection} ({len(qdf)} hosts) <<<", flush=True)
        for idx, hrow in qdf.iterrows():
            hostname = str(hrow["hostname"])
            key = f"{collection}:{hostname}"
            if key in done:
                continue

            free_gb = _free_disk_gb(survey_dir)
            if free_gb < MIN_FREE_GB:
                msg = f"[STOP] Free disk dropped to {free_gb:.2f} GB (< {MIN_FREE_GB} GB). Halting cleanly."
                print(msg, flush=True)
                with err_log.open("a") as fh:
                    fh.write(msg + "\n")
                return

            host_planets = planets_100[planets_100["hostname"] == hostname].copy()
            # Run full physical injection-recovery calibration on the top 10 closest/highest-priority ESPRESSO hosts
            do_inj = (collection == "ESPRESSO" and idx < 10)
            try:
                process_host(
                    hostname=hostname,
                    collection=collection,
                    host_planets=host_planets,
                    survey_dir=survey_dir,
                    cache_dir=cache_dir,
                    run_injection=do_inj,
                )
                done.add(key)
                _save_done(done_path, done)
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc()
                print(f"  [ERROR] {key} failed: {exc}", flush=True)
                with err_log.open("a") as fh:
                    fh.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {key} ---\n{tb}\n")
                # Clean any partial files and move on
                slug = hostname.lower().replace(" ", "_").replace("'", "")
                for leftover in cache_dir.glob(f"{slug}_{collection.lower()}_*"):
                    leftover.unlink(missing_ok=True)

    print("\n=== OVERNIGHT SURVEY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
