"""NASA Exoplanet Archive TAP client."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import requests

NEA_TAP_SYNC = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Gravitational constant * Solar mass in (m^3 s^-2)
GM_SUN = 1.3271244e20


def query_exoplanets(max_dist_pc: float = 100.0, timeout: int = 120) -> pd.DataFrame:
    """Fetch confirmed exoplanets within max_dist_pc from pscomppars."""
    adql = f"""
    SELECT
        pl_name,
        hostname,
        ra,
        dec,
        sy_dist,
        sy_vmag,
        st_teff,
        st_mass,
        st_rad,
        st_radv,
        tran_flag,
        rv_flag,
        pl_orbper,
        pl_orbpererr1,
        pl_tranmid,
        pl_orbtper,
        pl_orbeccen,
        pl_orblper,
        pl_orbsmax,
        pl_orbincl,
        pl_rade,
        pl_bmasse,
        pl_eqt
    FROM pscomppars
    WHERE sy_dist IS NOT NULL
      AND sy_dist <= {max_dist_pc:.2f}
      AND pl_orbper IS NOT NULL
    ORDER BY sy_dist ASC
    """
    resp = requests.post(
        NEA_TAP_SYNC,
        data={"query": adql, "format": "csv"},
        timeout=timeout,
    )
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))

    # Compute edge-on circular orbital speed K_max = (2*pi*G*M_star / P)^(1/3) in km/s
    p_sec = df["pl_orbper"] * 86400.0
    m_star = df["st_mass"].astype(float)
    df["k_max_kms"] = np.cbrt(2.0 * np.pi * GM_SUN * m_star / p_sec) / 1000.0
    # If inclination is known (transiting), estimate K_p = K_max * sin(i)
    incl_rad = np.deg2rad(df["pl_orbincl"].astype(float))
    df["kp_est_kms"] = np.where(np.isfinite(incl_rad), df["k_max_kms"] * np.sin(incl_rad), np.nan)
    return df
