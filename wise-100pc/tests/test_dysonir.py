"""Unit tests for physical two-component Dyson blackbody recovery and upper-limit Fisher calibration."""

from __future__ import annotations

import numpy as np

from dysonir.sed_model import (
    WISE_F0_JY,
    WISE_WAVE_UM,
    compute_gamma_upper_limit,
    fit_dyson_blackbody,
    planck_fnu_ratio,
)


def test_dyson_blackbody_exact_recovery() -> None:
    """Inject a T_w=300 K, gamma=0.01 (1%) Dyson swarm around a 5777 K solar twin and verify exact recovery."""
    t_star = 5777.0
    t_true = 300.0
    gamma_true = 0.01

    # Photospheric WISE mags of a solar twin at 50 pc (~G=8.3, W1-W4 ~ 6.8)
    w_phot = np.array([6.80, 6.82, 6.81, 6.80], dtype=float)
    f_phot = WISE_F0_JY * (10.0 ** (-0.4 * w_phot))
    b_star = planck_fnu_ratio(WISE_WAVE_UM, t_star)
    b_w = planck_fnu_ratio(WISE_WAVE_UM, t_true)
    f_excess = gamma_true * f_phot * ((t_star / t_true) ** 4) * (b_w / b_star)
    f_obs = f_phot + f_excess
    w_obs = -2.5 * np.log10(f_obs / WISE_F0_JY)
    w_err = np.array([0.025, 0.025, 0.030, 0.080], dtype=float)

    res = fit_dyson_blackbody(w_obs, w_phot, w_err, teff_star_k=t_star)
    assert abs(res["dyson_t_k"] - t_true) <= 10.0, res
    assert abs(res["dyson_gamma"] - gamma_true) / gamma_true < 0.05, res
    assert res["dyson_z"] > 20.0, res

    # Null star (zero excess) -> gamma_hat == 0, z == 0
    res_null = fit_dyson_blackbody(w_phot, w_phot, w_err, teff_star_k=t_star)
    assert res_null["dyson_gamma"] == 0.0
    assert res_null["dyson_z"] == 0.0

    # 5-sigma upper limit at 300 K should be well below 1% (~0.05-0.1%)
    lim = compute_gamma_upper_limit(w_phot, w_err, teff_star_k=t_star, t_waste_k=300.0, n_sigma=5.0)
    assert 1e-4 < lim < 3e-3, lim
