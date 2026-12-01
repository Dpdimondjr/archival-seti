"""Raw-flux synthetic technosignature injection helpers for end-to-end TESS pipeline calibration."""

from __future__ import annotations

from typing import Any
import numpy as np


def _clone_lc(lc: dict[str, Any]) -> dict[str, Any]:
    out = dict(lc)
    for k in ("flux_pdc", "flux_sap"):
        if k in out and out[k] is not None:
            out[k] = np.array(out[k], dtype=np.float64, copy=True)
    return out


def inject_arnold_asymmetric_transit(
    lcs: list[dict[str, Any]],
    period_d: float,
    t0_bjd: float,
    dur_d: float,
    asym_depth: float,
) -> list[dict[str, Any]]:
    """Inject an Arnold (2005) / disintegrating-tail asymmetric egress wing directly into PDC & SAP fluxes."""
    out = []
    h = 0.5 * dur_d
    for lc in lcs:
        c = _clone_lc(lc)
        t_bjd = c["time_btjd"] + c["bjd_offset"]
        phase = ((t_bjd - t0_bjd + 0.5 * period_d) % period_d) - 0.5 * period_d
        # Smooth asymmetric trailing wing (egress tail from 0 to +1.2*h, zero on ingress side)
        wing = np.where((phase > 0.0) & (phase < 1.3 * h), asym_depth * (phase / h) * np.exp(-1.5 * (phase / h) ** 2), 0.0)
        c["flux_pdc"] -= wing
        c["flux_sap"] -= wing
        out.append(c)
    return out


def inject_cloaking_pulse_in_transit(
    lcs: list[dict[str, Any]],
    period_d: float,
    t0_bjd: float,
    dur_d: float,
    cloak_amp: float,
) -> list[dict[str, Any]]:
    """Inject a Kipping & Teachey (2016) narrow central brightening bump inside every transit."""
    out = []
    sig = 0.12 * dur_d
    for lc in lcs:
        c = _clone_lc(lc)
        t_bjd = c["time_btjd"] + c["bjd_offset"]
        phase = ((t_bjd - t0_bjd + 0.5 * period_d) % period_d) - 0.5 * period_d
        bump = cloak_amp * np.exp(-0.5 * (phase / sig) ** 2)
        c["flux_pdc"] += bump
        c["flux_sap"] += bump
        out.append(c)
    return out


def inject_boyajian_dip(
    lc: dict[str, Any],
    t0_btjd: float,
    dur_hr: float,
    depth: float,
) -> dict[str, Any]:
    """Inject an isolated asymmetric Boyajian-style dip into PDC & SAP fluxes."""
    c = _clone_lc(lc)
    dt = c["time_btjd"] - t0_btjd
    sig_l = (0.35 * dur_hr) / 24.0
    sig_r = (0.75 * dur_hr) / 24.0
    dip = depth * np.where(dt < 0.0, np.exp(-0.5 * (dt / sig_l) ** 2), np.exp(-0.5 * (dt / sig_r) ** 2))
    c["flux_pdc"] -= dip
    c["flux_sap"] -= dip
    return c


def inject_square_pulse(
    lc: dict[str, Any],
    t0_btjd: float,
    dur_min: float,
    amp: float,
) -> dict[str, Any]:
    """Inject a symmetric flat-top artificial optical pulse into PDC & SAP fluxes."""
    c = _clone_lc(lc)
    dt = c["time_btjd"] - t0_btjd
    hw = 0.5 * (dur_min / 1440.0)
    x = np.abs(dt / hw)
    pulse = amp * 0.5 * (np.tanh((1.0 - x) / 0.08) + 1.0)
    c["flux_pdc"] += pulse
    c["flux_sap"] += pulse
    return c


def inject_fred_flare(
    lc: dict[str, Any],
    t0_btjd: float,
    tau_rise_min: float,
    tau_decay_min: float,
    amp: float,
) -> dict[str, Any]:
    """Inject a realistic astrophysical FRED stellar flare (should be REJECTED by Mode 3!)."""
    c = _clone_lc(lc)
    dt = c["time_btjd"] - t0_btjd
    tr = tau_rise_min / 1440.0
    td = tau_decay_min / 1440.0
    flare = amp * np.where(dt < 0.0, np.exp(np.clip(dt / tr, -50.0, 0.0)), np.exp(np.clip(-dt / td, -50.0, 0.0)))
    c["flux_pdc"] += flare
    c["flux_sap"] += flare
    return c
