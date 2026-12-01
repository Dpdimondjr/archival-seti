"""Comprehensive unit & synthetic injection-recovery tests for tessseti (Modes 1, 2, 3 + vetoes)."""

from __future__ import annotations

import numpy as np

from tessseti.anomalies import search_aperiodic_dippers, search_non_fred_pulses
from tessseti.inject import (
    inject_arnold_asymmetric_transit,
    inject_boyajian_dip,
    inject_cloaking_pulse_in_transit,
    inject_fred_flare,
    inject_square_pulse,
)
from tessseti.morphology import analyze_transit_morphology, symmetric_transit_model


def _make_synthetic_spoc_lc(
    sector: int = 1,
    t_start: float = 2000.0,
    dur_days: float = 26.0,
    cadence_s: float = 120.0,
    sigma: float = 4e-4,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed + sector)
    dt = cadence_s / 86400.0
    t = np.arange(t_start, t_start + dur_days, dt, dtype=np.float64)
    # Add a realistic downlink gap in the middle of the sector
    mid = t_start + 0.5 * dur_days
    keep = np.abs(t - mid) > 0.5
    t = t[keep]
    # Add smooth stellar rotation (~0.3% sine)
    rot = 1.0 + 0.003 * np.sin(2.0 * np.pi * t / 7.3)
    noise_pdc = rng.normal(0.0, sigma, size=len(t))
    noise_sap = rng.normal(0.0, sigma * 1.1, size=len(t))
    return {
        "tic_id": 999999999,
        "sector": sector,
        "camera": 1,
        "ccd": 1,
        "tmag": 9.5,
        "crowdsap": 0.99,
        "flfrcsap": 0.92,
        "bjd_offset": 2457000.0,
        "cadence_s": cadence_s,
        "time_btjd": t,
        "flux_pdc": rot + noise_pdc,
        "err_pdc": np.full(len(t), sigma, dtype=np.float64),
        "flux_sap": rot * (1.0 + 0.002 * (t - t_start) / dur_days) + noise_sap,
        "err_sap": np.full(len(t), sigma * 1.1, dtype=np.float64),
        "sap_bkg": 100.0 + rng.normal(0.0, 2.0, size=len(t)),
        "mom_c1": 500.0 + rng.normal(0.0, 0.005, size=len(t)),
        "mom_c2": 500.0 + rng.normal(0.0, 0.005, size=len(t)),
        "desat_times": np.array([t_start + 5.0, t_start + 20.0], dtype=np.float64),
        "data_url": "mast:TESS/product/synthetic_lc.fits",
    }


def _add_symmetric_planet(lcs: list[dict], period_d: float, t0_bjd: float, depth: float, dur_d: float) -> list[dict]:
    out = []
    for lc in lcs:
        c = dict(lc)
        c["flux_pdc"] = lc["flux_pdc"].copy()
        c["flux_sap"] = lc["flux_sap"].copy()
        t_bjd = c["time_btjd"] + c["bjd_offset"]
        phase = ((t_bjd - t0_bjd + 0.5 * period_d) % period_d) - 0.5 * period_d
        mod = symmetric_transit_model(phase, 0.0, depth, 0.5 * dur_d, 0.14, 0.35)
        c["flux_pdc"] *= mod
        c["flux_sap"] *= mod
        out.append(c)
    return out


def test_mode1_asymmetry_cloaking_and_drift_invariance() -> None:
    per = 3.21
    t0_true = 2459001.2
    dur_d = 2.6 / 24.0
    base_lcs = [_make_synthetic_spoc_lc(sector=s, t_start=2000.0 + 28.0 * (s - 1), seed=10 + s) for s in (1, 2)]
    sym_lcs = _add_symmetric_planet(base_lcs, period_d=per, t0_bjd=t0_true, depth=0.01, dur_d=dur_d)

    # 1) Feed an ephemeris drifted by +10 minutes -> re-centering MUST kill fake asymmetry!
    planet = {
        "pl_name": "SYNTH b",
        "hostname": "SYNTH",
        "tic_int": 999999999,
        "pl_orbper": per,
        "pl_tranmid": t0_true - 10.0 / 1440.0,
        "pl_trandur": 2.6,
        "pl_trandep": 1.0,
        "sy_tmag": 9.5,
    }
    res_sym = analyze_transit_morphology(sym_lcs, planet)
    assert res_sym is not None
    assert abs(res_sym["fit_dt_min"] - 10.0) < 1.5
    assert abs(res_sym["z_asym_signed"]) < 3.0, f"Symmetric drifted transit faked asymmetry: {res_sym}"
    assert res_sym["z_cloak"] < 3.5

    # 2) Inject Arnold asymmetric egress tail -> recovered cleanly in BOTH PDC & SAP!
    asym_lcs = inject_arnold_asymmetric_transit(sym_lcs, period_d=per, t0_bjd=t0_true, dur_d=dur_d, asym_depth=0.0025)
    res_asym = analyze_transit_morphology(asym_lcs, planet)
    assert res_asym is not None
    assert res_asym["z_asym_signed"] > 10.0, f"Failed to recover Arnold egress tail: {res_asym}"
    assert res_asym["z_asym_sap"] > 8.0
    assert res_asym["z_asym_signed"] > res_asym["null_asym_max"] + 5.0

    # 3) Inject Kipping-Teachey central transit-cloaking brightening bump -> recovered cleanly!
    cloak_lcs = inject_cloaking_pulse_in_transit(sym_lcs, period_d=per, t0_bjd=t0_true, dur_d=dur_d, cloak_amp=0.0025)
    res_cloak = analyze_transit_morphology(cloak_lcs, planet)
    assert res_cloak is not None
    assert res_cloak["z_cloak"] > 10.0, f"Failed to recover cloaking bump: {res_cloak}"
    assert res_cloak["z_cloak_sap"] > 8.0


def test_mode2_boyajian_dip_and_vetoes() -> None:
    lc = _make_synthetic_spoc_lc(sector=1, t_start=2000.0, cadence_s=120.0, sigma=4e-4, seed=99)
    # 1) Genuine asymmetric Boyajian dip at t=2008.5 (dur=6 hr, depth=1.5%)
    lc = inject_boyajian_dip(lc, t0_btjd=2008.5, dur_hr=6.0, depth=0.015)
    # 2) PDCSAP-only artifact at t=2016.5 (absent in SAP!) -> MUST fail vet_pass
    m_pdc_only = np.abs(lc["time_btjd"] - 2016.5) < 0.12
    lc["flux_pdc"][m_pdc_only] -= 0.012
    # 3) Blended background EB dip at t=2022.5 (huge centroid jump!) -> MUST fail vet_pass
    lc = inject_boyajian_dip(lc, t0_btjd=2022.5, dur_hr=4.0, depth=0.015)
    m_blend = np.abs(lc["time_btjd"] - 2022.5) < 0.12
    lc["mom_c1"][m_blend] += 0.08  # 16-sigma centroid jump!

    hits = search_aperiodic_dippers(lc, known_planets=None, z_thresh=12.0, min_depth=0.0025)
    passed = [h for h in hits if h["vet_pass"]]
    assert len(passed) == 1, f"Expected exactly 1 vetted Boyajian dip, got {hits}"
    assert abs(passed[0]["t0_btjd"] - 2008.5) < 0.15
    assert passed[0]["asym_idx"] > 0.15


def test_mode3_square_pulse_vs_fred_flare() -> None:
    lc = _make_synthetic_spoc_lc(sector=1, t_start=2000.0, dur_days=14.0, cadence_s=20.0, sigma=8e-4, seed=123)
    # 1) Realistic astrophysical FRED stellar flare at t=2003.0 -> MUST be rejected!
    lc = inject_fred_flare(lc, t0_btjd=2003.0, tau_rise_min=1.0, tau_decay_min=14.0, amp=0.06)
    # 2) Artificial symmetric flat-top square optical pulse at t=2010.5 -> MUST pass!
    lc = inject_square_pulse(lc, t0_btjd=2010.5, dur_min=12.0, amp=0.025)

    hits = search_non_fred_pulses(lc, z_thresh=12.0, min_amp=0.005)
    passed = [h for h in hits if h["vet_pass"]]
    assert len(passed) == 1, f"Expected 1 vetted square pulse (and FRED rejected), got {hits}"
    assert abs(passed[0]["t0_btjd"] - 2010.5) < 0.02
    assert passed[0]["delta_bic_sq_vs_fred"] > 40.0
    assert passed[0]["sym_ratio"] > 0.65
