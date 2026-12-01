"""Unit and synthetic end-to-end tests for lasertomo."""

from __future__ import annotations

import numpy as np
import pytest

from lasertomo.inject import inject_orbiting_lasers
from lasertomo.orbit import unit_orbital_velocity
from lasertomo.residuals import C_KMS, build_residuals
from lasertomo.tomography import scan_kp_lambda


def test_circular_orbit_sign_and_quadrature() -> None:
    p = 10.0
    t0 = 2459000.0
    times = t0 + np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    u = unit_orbital_velocity(times, period_d=p, t_tran=t0, ecc=0.0)
    np.testing.assert_allclose(u, [0.0, 1.0, 0.0, -1.0, 0.0], atol=1e-12)


def test_eccentric_orbit_transit_zero() -> None:
    p = 10.0
    t0 = 2459000.0
    ecc = 0.25
    omega_s = 40.0
    u = unit_orbital_velocity(np.array([t0, t0 + 0.01]), period_d=p, t_tran=t0, ecc=ecc, omega_star_deg=omega_s)
    # At inferior conjunction on an eccentric orbit, cos(nu + omega_p) = 0 so u = e * cos(omega_p) = -e * cos(omega_s)
    assert abs(u[0] - (-ecc * np.cos(np.deg2rad(omega_s)))) < 1e-6
    assert u[1] > u[0]
    # Time-averaged radial velocity over a full orbit must be 0
    grid = t0 + np.linspace(0.0, p, 2000, endpoint=False)
    assert abs(np.mean(unit_orbital_velocity(grid, period_d=p, t_tran=t0, ecc=ecc, omega_star_deg=omega_s))) < 1e-4


def test_end_to_end_laser_recovery_and_false_positive_rejection() -> None:
    rng = np.random.default_rng(12345)
    n_ep = 60
    n_pix = 8000
    dv = 0.5
    wave = 5500.0 * np.exp((dv / C_KMS) * np.arange(n_pix))
    bjd = 2459000.0 + np.sort(rng.uniform(0, 400, size=n_ep))
    # Realistic Earth BERV sinusoid (~20 km/s over 365.25 d)
    berv = 20.0 * np.sin(2.0 * np.pi * (bjd - 2459000.0) / 365.25)

    # Synthetic star with absorption lines + photon noise + throughput variations
    base = np.full(n_pix, 1e-13, dtype=np.float64)
    for center in [1200, 2600, 4100, 6200]:
        px = np.arange(n_pix)
        base -= 4e-14 * np.exp(-0.5 * ((px - center) / 4.5) ** 2)

    err_base = np.full((n_ep, n_pix), 1.5e-15, dtype=np.float64)
    scale_true = rng.uniform(0.6, 1.4, size=n_ep)
    flux = base[None, :] * scale_true[:, None] + rng.normal(0.0, err_base * scale_true[:, None])
    err = err_base * scale_true[:, None]

    # Add three NASTY false positives:
    # 1) Strong Earth-frame telluric/airglow emission line moving with BERV (variable amplitude!)
    for i in range(n_ep):
        pos_topo = 5000.0 + berv[i] / dv
        px = np.arange(n_pix)
        airglow_amp = (1.5e-14 + 0.8e-14 * np.sin(0.3 * i)) * scale_true[i]
        flux[i] += airglow_amp * np.exp(-0.5 * ((px - pos_topo) / 1.8) ** 2)
    # 2) Strong stellar flare at Kp=0 in 5 epochs
    for i in [5, 6, 7, 20, 21]:
        px = np.arange(n_pix)
        flux[i] += 2.5e-14 * scale_true[i] * np.exp(-0.5 * ((px - 3000.0) / 2.5) ** 2)
    # 3) Massive 200-sigma single-epoch cosmic ray
    flux[12, 6800:6802] += 3e-13

    # Now inject ONE real orbiting laser at pixel 4000, Kp = 32 km/s, P = 11.18 d
    p_orb = 11.18465
    t0 = 2459002.0
    u_orb = unit_orbital_velocity(bjd, period_d=p_orb, t_tran=t0, ecc=0.0)
    w_inj = float(wave[4000])
    eirp_inj = 2.0e15  # Watts at 1.3 pc (~0.7 W through 10m dish)
    flux_inj = inject_orbiting_lasers(
        wave=wave,
        flux=flux.astype(np.float32),
        u_orb=u_orb,
        injections=[{"wave_bary_A": w_inj, "kp_kms": 32.0, "eirp_w": eirp_inj}],
        dist_pc=1.301,
        dv_kms=dv,
        spec_res=140000.0,
    )

    good = np.ones((n_ep, n_pix), dtype=np.bool_)
    cube = build_residuals(
        wave=wave,
        flux=flux_inj,
        err=err.astype(np.float32),
        good=good,
        bjd=bjd,
        berv_kms=berv,
        dv_kms=dv,
        spec_res=140000.0,
        cont_window_px=301,
    )
    kp_grid = np.arange(0.0, 50.0, 2.0)
    res = scan_kp_lambda(
        cube=cube,
        u_orb=u_orb,
        kp_grid=kp_grid,
        dist_pc=1.301,
        z_thresh=5.5,
        kp_min_orbit=4.0,
    )

    # Top vetted survivor MUST be our injected orbiting laser, and NO false positives survive!
    survivors = res.candidates[res.candidates["vet_pass"]]
    assert len(survivors) == 1, f"Expected exactly 1 survivor, got:\n{res.candidates}"
    top = survivors.iloc[0]
    assert abs(top["p0"] - 4000) <= 2
    assert abs(top["kp_kms"] - 32.0) <= 2.0
    assert top["z_cal"] > 12.0
    assert 0.65 <= top["eirp_w"] / eirp_inj <= 1.35
