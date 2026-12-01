"""Exact Keplerian planetary orbital velocity kinematics."""

from __future__ import annotations

import numpy as np


def solve_kepler(mean_anom: np.ndarray, ecc: float, tol: float = 1e-12, max_iter: int = 50) -> np.ndarray:
    """Solve Kepler's equation M = E - e sin(E) for eccentric anomaly E."""
    m = np.mod(mean_anom, 2.0 * np.pi)
    if ecc == 0.0:
        return m
    e_anom = m + ecc * np.sin(m) + 0.5 * (ecc**2) * np.sin(2.0 * m)
    for _ in range(max_iter):
        f = e_anom - ecc * np.sin(e_anom) - m
        df = 1.0 - ecc * np.cos(e_anom)
        step = f / df
        e_anom = e_anom - step
        if np.max(np.abs(step)) < tol:
            break
    return e_anom


def unit_orbital_velocity(
    bjd: np.ndarray,
    period_d: float,
    t_tran: float | None = None,
    t_peri: float | None = None,
    ecc: float = 0.0,
    omega_star_deg: float = 90.0,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Return dimensionless planetary RV curve u(t) such that v_p(t) = K_p * u(t).

    Sign convention:
      - Positive v_p = receding from observer (redshifted).
      - At inferior conjunction / transit (phi = 0), u = 0 and du/dt > 0.
      - For circular orbit (e = 0) referenced to transit time t_tran:
            u(t) = sin(2*pi*((t - t_tran)/P + phase_offset))
      - For eccentric orbit (e > 0) with stellar argument of periastron omega_star:
            planet has omega_p = omega_star + pi, so
            u(t) = cos(nu(t) + omega_p) + e * cos(omega_p)
        If t_peri is not provided, t_peri is computed from t_tran (where nu_tr = pi/2 - omega_star).
    """
    t = np.asarray(bjd, dtype=np.float64)
    ecc = float(0.0 if ecc is None or not np.isfinite(ecc) else ecc)
    if ecc < 1e-6:
        if t_tran is not None and np.isfinite(t_tran):
            phi = (t - float(t_tran)) / period_d + phase_offset
            return np.sin(2.0 * np.pi * phi)
        if t_peri is not None and np.isfinite(t_peri):
            omega_s = np.deg2rad(90.0 if omega_star_deg is None or not np.isfinite(omega_star_deg) else omega_star_deg)
            omega_p = omega_s + np.pi
            nu = 2.0 * np.pi * ((t - float(t_peri)) / period_d + phase_offset)
            return np.cos(nu + omega_p)
        # Fallback if neither t_tran nor t_peri is given: reference to median epoch
        t0 = float(np.median(t))
        return np.sin(2.0 * np.pi * ((t - t0) / period_d + phase_offset))

    omega_s = np.deg2rad(90.0 if omega_star_deg is None or not np.isfinite(omega_star_deg) else omega_star_deg)
    omega_p = omega_s + np.pi

    if t_peri is None or not np.isfinite(t_peri):
        if t_tran is None or not np.isfinite(t_tran):
            t_peri_val = float(np.median(t))
        else:
            # At inferior conjunction (transit), true anomaly satisfies nu_tr + omega_star = pi/2
            nu_tr = 0.5 * np.pi - omega_s
            e_tr = 2.0 * np.arctan2(
                np.sqrt(1.0 - ecc) * np.sin(0.5 * nu_tr),
                np.sqrt(1.0 + ecc) * np.cos(0.5 * nu_tr),
            )
            m_tr = e_tr - ecc * np.sin(e_tr)
            t_peri_val = float(t_tran) - (m_tr / (2.0 * np.pi)) * period_d
    else:
        t_peri_val = float(t_peri)

    mean_anom = 2.0 * np.pi * ((t - t_peri_val) / period_d + phase_offset)
    e_anom = solve_kepler(mean_anom, ecc)
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(0.5 * e_anom),
        np.sqrt(1.0 - ecc) * np.cos(0.5 * e_anom),
    )
    return np.cos(nu + omega_p) + ecc * np.cos(omega_p)
