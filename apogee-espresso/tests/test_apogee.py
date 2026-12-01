"""Unit and synthetic injection-recovery tests for APOGEE DR17 near-IR laser search."""

from __future__ import annotations

import numpy as np

from lasertomo.apogee import (
    APOGEE_NPIX,
    APOGEE_SIGMA_LSF_PX,
    analyze_apstar,
    apogee_wave_grid,
    inject_apogee_laser,
)


def _make_synthetic_apstar(n_vis: int = 6, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    wave = apogee_wave_grid(APOGEE_NPIX)
    base = np.full(APOGEE_NPIX, 10000.0, dtype=np.float64)  # 1e-13 erg/s/cm^2/A
    # Add some realistic stellar absorption lines
    for c in [1200, 2800, 4400, 6100]:
        px = np.arange(APOGEE_NPIX)
        base -= 3500.0 * np.exp(-0.5 * ((px - c) / 3.0) ** 2)

    scales = rng.uniform(0.7, 1.3, size=n_vis)
    v_err = np.full((n_vis, APOGEE_NPIX), 50.0, dtype=np.float64) * scales[:, None]
    v_flux = base[None, :] * scales[:, None] + rng.normal(0.0, v_err)
    v_mask = np.zeros((n_vis, APOGEE_NPIX), dtype=np.int64)
    v_sky = rng.normal(50.0, 5.0, size=(n_vis, APOGEE_NPIX))
    v_sky_err = np.full((n_vis, APOGEE_NPIX), 5.0, dtype=np.float64)
    v_tell = np.ones((n_vis, APOGEE_NPIX), dtype=np.float64)

    # Inject:
    # 1) single-pixel cosmic ray in visit 1 (unmasked!)
    # 2) sky line in visit 2
    # 3) -18% telluric dip in visits 0,1,2,3,5 (so visit 4 looks artificially "high" in residual, but has 0% excess above continuum!)
    # 4) gentle 2.5% low-contrast continuum bump at pixel 4000 across all visits
    v_flux[1, 3000] += 5000.0
    px = np.arange(APOGEE_NPIX)
    v_flux[2] += 1500.0 * np.exp(-0.5 * ((px - 5000.0) / APOGEE_SIGMA_LSF_PX) ** 2)
    v_sky[2] += 800.0 * np.exp(-0.5 * ((px - 5000.0) / APOGEE_SIGMA_LSF_PX) ** 2)
    for vi in (0, 1, 2, 3, 5):
        v_flux[vi] -= 1800.0 * scales[vi] * np.exp(-0.5 * ((px - 6800.0) / APOGEE_SIGMA_LSF_PX) ** 2)
    for vi in range(n_vis):
        v_flux[vi] += 250.0 * scales[vi] * np.exp(-0.5 * ((px - 4000.0) / APOGEE_SIGMA_LSF_PX) ** 2)

    visits = [
        {"visit_idx": i, "filename": f"apVisit-dr17-9999-{58800+i}-001.fits", "plate": "9999", "mjd": 58800 + i, "fiber": 1, "jd": 2458800.5 + i, "bc_kms": -15.0 + 5.0 * i, "vhelio_kms": 10.0, "snr": 200.0}
        for i in range(n_vis)
    ]
    return {
        "apogee_id": "2M_SYNTH",
        "telescope": "apo25m",
        "field": "TEST",
        "vhelio_avg": 10.0,
        "wave": wave,
        "v_flux": v_flux.astype(np.float32),
        "v_err": v_err.astype(np.float32),
        "v_mask": v_mask,
        "v_sky": v_sky.astype(np.float32),
        "v_sky_err": v_sky_err.astype(np.float32),
        "v_tell": v_tell.astype(np.float32),
        "visits": visits,
    }


def test_apogee_persistent_and_intermittent_laser_recovery() -> None:
    star = _make_synthetic_apstar(n_vis=6)
    dist_pc = 20.0
    # 1) Inject a persistent 1550 nm (15500 A) continuous laser across all 6 visits
    star_inj = inject_apogee_laser(star, wave_bary_A=15500.0, eirp_w=5e20, dist_pc=dist_pc)
    # 2) Inject an intermittent / beamed laser at 16100 A in visit 3 only
    star_inj = inject_apogee_laser(star_inj, wave_bary_A=16100.0, eirp_w=5e20, dist_pc=dist_pc, visit_indices=[3])

    s_cands, d_cands = analyze_apstar(star_inj, dist_pc=dist_pc, z_static_thresh=10.0, z_diff_thresh=10.0)
    s_pass = [c for c in s_cands if c["vet_pass"]]
    d_pass = [c for c in d_cands if c["vet_pass"]]

    # Persistent 15500 A laser recovered cleanly, sky line (5000), 1-px CR (3000), and 2.5% bump (4000) rejected!
    assert len(s_pass) == 1, f"Expected 1 static survivor, got {s_cands}"
    assert abs(s_pass[0]["wave_rest_A"] - 15500.0) < 0.5
    assert s_pass[0]["contrast_pct"] > 10.0
    assert 0.65 <= s_pass[0]["eirp_w"] / 5e20 <= 1.35

    # Intermittent 16100 A laser in visit 3 recovered cleanly, sky line (5000), CR (3000), and comparison-visit telluric dip (6800) rejected!
    assert len(d_pass) == 1, f"Expected 1 diff survivor, got {d_cands}"
    assert abs(d_pass[0]["wave_rest_A"] - 16100.0) < 0.5
    assert d_pass[0]["visit_idx"] == 3
    assert d_pass[0]["excess_above_bg_pct"] > 10.0
    # Verify exact rest -> topocentric shift: vhelio=+10, bc(v3)=0 => w_topo = w_rest * (1 + 10/c)
    assert abs(d_pass[0]["wave_topo_A"] - d_pass[0]["wave_rest_A"] * (1.0 + 10.0 / 299792.458)) < 0.05
    assert 0.65 <= d_pass[0]["eirp_w"] / 5e20 <= 1.35
