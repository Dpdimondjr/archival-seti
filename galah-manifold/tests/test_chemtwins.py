"""Unit tests for wide-binary 6D matching, RA-shifted null, Tc engulfment fit, and heavy-element anomaly scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chemtwins.anomalies import (
    BULK_ELEMENTS,
    HEAVY_ELEMENTS,
    TC_LODDERS_K,
    score_chemical_twins,
    screen_single_fgk_outliers,
)
from chemtwins.binaries import find_wide_binaries, run_ra_shifted_null


def test_wide_binary_matcher_and_ra_null() -> None:
    rng = np.random.default_rng(42)
    n_field = 400
    df = pd.DataFrame(
        {
            "sobject_id": np.arange(1, n_field + 1, dtype=np.int64),
            "gaiadr3_source_id": np.arange(1001, 1001 + n_field, dtype=np.int64),
            "ra": rng.uniform(10.0, 40.0, n_field),
            "dec": rng.uniform(-30.0, -5.0, n_field),
            "parallax": rng.uniform(2.0, 12.0, n_field),
            "parallax_error": np.full(n_field, 0.03),
            "pmra": rng.normal(0.0, 25.0, n_field),
            "pmra_error": np.full(n_field, 0.04),
            "pmdec": rng.normal(0.0, 25.0, n_field),
            "pmdec_error": np.full(n_field, 0.04),
            "rv_comp_1": rng.normal(0.0, 30.0, n_field),
            "e_rv_comp_1": np.full(n_field, 0.2),
            "teff": rng.uniform(5000, 6200, n_field),
            "logg": rng.uniform(4.1, 4.5, n_field),
            "fe_h": rng.normal(0.0, 0.2, n_field),
            "snr_px_ccd3": np.full(n_field, 60.0),
            "ruwe": np.full(n_field, 1.0),
            "flag_sp": np.zeros(n_field, dtype=int),
            "phot_g_mean_mag": rng.uniform(10.0, 13.0, n_field),
        }
    )

    # Inject 2 true physical co-moving binaries at d=100 pc (plx=10 mas), sep = 15" = 1500 AU
    true_rows = []
    for k, (ra0, dec0) in enumerate([(20.0, -15.0), (30.0, -20.0)]):
        for comp, d_arcsec in [(0, 0.0), (1, 15.0)]:
            sid = 9000 + 2 * k + comp
            true_rows.append(
                {
                    "sobject_id": sid,
                    "gaiadr3_source_id": 90000 + 2 * k + comp,
                    "ra": ra0 + (d_arcsec / 3600.0) / np.cos(np.deg2rad(dec0)),
                    "dec": dec0,
                    "parallax": 10.0 + comp * 0.02,
                    "parallax_error": 0.02,
                    "pmra": -18.5 + comp * 0.1,
                    "pmra_error": 0.03,
                    "pmdec": 12.2 - comp * 0.08,
                    "pmdec_error": 0.03,
                    "rv_comp_1": 24.0 + comp * 0.4,
                    "e_rv_comp_1": 0.15,
                    "teff": 5800.0 + comp * 50.0,
                    "logg": 4.4,
                    "fe_h": 0.02,
                    "snr_px_ccd3": 85.0,
                    "ruwe": 1.02,
                    "flag_sp": 0,
                    "phot_g_mean_mag": 10.5 + comp * 0.2,
                }
            )
    full = pd.concat([df, pd.DataFrame(true_rows)], ignore_index=True)

    pairs = find_wide_binaries(full)
    assert len(pairs) == 2, f"Expected 2 injected binaries, got {len(pairs)}"
    assert np.all(np.abs(pairs["sep_au"] - 1500.0) < 30.0)

    # RA-shifted null MUST find 0 false binaries
    null_pairs = run_ra_shifted_null(full, ra_shift_deg=1.5)
    assert len(null_pairs) == 0


def _make_twin_row(idx: int, overrides: dict[str, float]) -> dict[str, float]:
    row: dict[str, float] = {
        "sobject_id_1": 1000 + idx,
        "sobject_id_2": 2000 + idx,
        "gaia_id_1": 10000 + idx,
        "gaia_id_2": 20000 + idx,
        "ra_1": 120.0,
        "dec_1": -30.0,
        "sep_arcsec": 12.0,
        "sep_au": 1800.0,
        "dist_pc": 150.0,
        "dv_tan_kms": 0.3,
        "drv_kms": 0.2,
        "teff_1": 5800.0,
        "teff_2": 5770.0,
        "dteff": 30.0,
        "logg_1": 4.40,
        "logg_2": 4.38,
        "dlogg": 0.02,
        "fe_h_1": 0.0,
        "fe_h_2": 0.0,
        "e_fe_h_1": 0.03,
        "e_fe_h_2": 0.03,
        "snr_1": 90.0,
        "snr_2": 88.0,
        "ruwe_1": 1.0,
        "ruwe_2": 1.0,
        "vsini_1": 5.0,
        "vsini_2": 5.2,
    }
    all_els = sorted(set(BULK_ELEMENTS + HEAVY_ELEMENTS + ["c", "o", "zn", "k", "cu"]))
    for el in all_els:
        row[f"{el}_fe_1"] = 0.0
        row[f"{el}_fe_2"] = 0.0
        row[f"e_{el}_fe_1"] = 0.04
        row[f"e_{el}_fe_2"] = 0.04
        row[f"flag_{el}_fe_1"] = 0
        row[f"flag_{el}_fe_2"] = 0
    row.update(overrides)
    return row


def test_chemical_twin_classifier_separates_agb_engulfment_and_isolated_spike() -> None:
    rng = np.random.default_rng(7)
    rows = []
    # 30 normal identical twin pairs (needed to calibrate empirical scatter ~0.03 dex)
    all_els = sorted(set(BULK_ELEMENTS + HEAVY_ELEMENTS + ["c", "o", "zn", "k", "cu"]))
    for i in range(30):
        ov = {f"{el}_fe_1": float(rng.normal(0.0, 0.025)) for el in all_els}
        rows.append(_make_twin_row(i, ov))

    # Pair 30: Classic AGB s-process mass-transfer Ba star (Ba, La, Ce, Y, Zr all +0.75 dex)
    rows.append(_make_twin_row(30, {"ba_fe_1": 0.80, "la_fe_1": 0.72, "ce_fe_1": 0.75, "y_fe_1": 0.65, "zr_fe_1": 0.70}))

    # Pair 31: Rocky planet engulfment (monotonic positive Tc slope: +0.25 dex per 1000 K + Δ[Fe/H]=+0.12)
    eng = {"fe_h_1": 0.12, "fe_h_2": 0.0}
    for el in all_els:
        tc = TC_LODDERS_K[el]
        if tc >= 700:
            # Delta[X/H] = 0.25 * (Tc - 1000)/1000 => Delta[X/Fe] = Delta[X/H] - 0.12
            eng[f"{el}_fe_1"] = 0.25 * (tc - 1000.0) / 1000.0 - 0.12
    rows.append(_make_twin_row(31, eng))

    # Pair 32: Isolated heavy/fissile-daughter spike (+0.85 dex in Ru & Eu ONLY, bulk & s-process completely flat!)
    rows.append(_make_twin_row(32, {"ru_fe_1": 0.85, "eu_fe_1": 0.65}))

    scored = score_chemical_twins(pd.DataFrame(rows))
    assert scored.loc[30, "class_label"] == "AGB_BA_STAR"
    assert scored.loc[31, "class_label"] == "TC_ENGULFMENT"
    assert scored.loc[31, "tc_slope_per_1000k"] > 0.20
    assert scored.loc[32, "class_label"] == "ISOLATED_HEAVY_CAND"
    assert scored.loc[32, "top_heavy_el"] in ("ru", "eu")
    assert abs(scored.loc[32, "top_heavy_z"]) > 10.0


def test_single_fgk_outlier_screen_recovers_przybylski_spike() -> None:
    rng = np.random.default_rng(9)
    n = 120
    data: dict[str, np.ndarray] = {"fe_h": rng.normal(0.0, 0.05, n)}
    for el in HEAVY_ELEMENTS:
        data[f"{el}_fe"] = rng.normal(0.0, 0.05, n)
        data[f"e_{el}_fe"] = np.full(n, 0.05)
        data[f"flag_{el}_fe"] = np.zeros(n, dtype=int)
    df = pd.DataFrame(data)
    # Inject a Przybylski-like lanthanide + Ru/Mo outlier at index 0
    for el in ("ru", "mo", "eu", "nd", "sm"):
        df.loc[0, f"{el}_fe"] = 1.20

    res = screen_single_fgk_outliers(df, min_feh=-0.5)
    assert res.loc[0, "n_r_exotic_rich"] >= 4
    assert res.loc[0, "max_heavy_z"] > 12.0
    assert int((res.loc[1:, "n_r_exotic_rich"] >= 3).sum()) == 0
