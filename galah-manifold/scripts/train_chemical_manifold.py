"""Train & benchmark Track A PyTorch chemical-manifold models on all ~172k quiet GALAH DR4 FGK dwarfs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from chemtwins.anomalies import TC_LODDERS_K
from chemtwins.deep_manifold import (
    fit_and_score_isoforest,
    fit_and_score_ridge_loo,
    prepare_manifold_data,
    score_cvae,
    score_masked_ae_loo,
    train_cvae,
    train_masked_ae,
)

OUT = ROOT / "outputs" / "deep_manifold"
OUT.mkdir(parents=True, exist_ok=True)


def run_injection_benchmark(
    ds,
    test_idx: np.ndarray,
    ae_model,
    cvae_model,
    train_idx: np.ndarray,
    n_sub: int = 8000,
    n_inj: int = 400,
    seed: int = 99,
) -> dict[str, dict[str, dict[str, float]]]:
    """Benchmark MaskedChemAE, ChemCVAE, Linear Ridge LOO, IsolationForest, and 1D Z on 4 anomaly classes."""
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(test_idx, size=min(n_sub, len(test_idx)), replace=False)
    x_base = ds.x_norm[sub_idx].copy()
    m_base = ds.mask[sub_idx].copy()
    c_base = ds.ctx_norm[sub_idx].copy()
    els = ds.elements
    el_to_j = {e: j for j, e in enumerate(els)}

    scenarios = ["fissile_heavy_ratio", "tc_engulfment", "single_elem_spike", "odd_even_z_break"]
    results: dict[str, dict[str, dict[str, float]]] = {}

    # Pre-score clean subset for fast reuse
    ae_clean = score_masked_ae_loo(ae_model, x_base, m_base, c_base)
    cvae_clean = score_cvae(cvae_model, x_base, m_base, c_base)
    ridge_clean = fit_and_score_ridge_loo(ds, train_idx, x_base, m_base, c_base)
    iso_clean = fit_and_score_isoforest(ds, train_idx, x_base, c_base)
    z1d_clean = np.nanmean(np.where(m_base > 0.5, x_base**2, np.nan), axis=1)

    for scen in scenarios:
        # Clone n_inj stars and inject physical perturbation in RAW dex, then re-standardize!
        inj_pick = rng.choice(len(sub_idx), size=n_inj, replace=False)
        x_inj_raw = ds.x_raw[sub_idx[inj_pick]].copy()
        m_inj = m_base[inj_pick].copy()
        c_inj = c_base[inj_pick].copy()

        for k in range(n_inj):
            if scen == "fissile_heavy_ratio":
                # Subtle +0.30 dex on Ba/Nd and -0.25 dex on Y/La (impossible s-process ratio!)
                for e, dv in [("ba", +0.30), ("nd", +0.35), ("y", -0.25), ("la", -0.30)]:
                    if e in el_to_j and m_inj[k, el_to_j[e]] > 0.5:
                        x_inj_raw[k, el_to_j[e]] += dv
            elif scen == "tc_engulfment":
                # +0.20 dex / 1000 K condensation-temperature tilt across all observed elements
                for j, e in enumerate(els):
                    if m_inj[k, j] > 0.5 and e in TC_LODDERS_K:
                        x_inj_raw[k, j] += 0.20 * (TC_LODDERS_K[e] - 1300.0) / 1000.0
            elif scen == "single_elem_spike":
                obs_js = np.flatnonzero(m_inj[k] > 0.5)
                if len(obs_js):
                    j = int(rng.choice(obs_js))
                    x_inj_raw[k, j] += rng.choice([-1.0, 1.0]) * 0.32
            elif scen == "odd_even_z_break":
                # +0.18 dex on odd-Z (Na, Al, Sc, Cu, Mn, K) and -0.18 dex on even-Z (Mg, Si, Ca, Ti, Cr, Ni)
                for e in ["na", "al", "sc", "cu", "mn", "k"]:
                    if e in el_to_j and m_inj[k, el_to_j[e]] > 0.5:
                        x_inj_raw[k, el_to_j[e]] += 0.18
                for e in ["mg", "si", "ca", "ti", "cr", "ni"]:
                    if e in el_to_j and m_inj[k, el_to_j[e]] > 0.5:
                        x_inj_raw[k, el_to_j[e]] -= 0.18

        x_inj_norm = np.where(m_inj > 0.5, (x_inj_raw - ds.med[None, :]) / ds.scale[None, :], 0.0).astype(np.float32)

        ae_inj = score_masked_ae_loo(ae_model, x_inj_norm, m_inj, c_inj)
        cvae_inj = score_cvae(cvae_model, x_inj_norm, m_inj, c_inj)
        ridge_inj = fit_and_score_ridge_loo(ds, train_idx, x_inj_norm, m_inj, c_inj)
        iso_inj = fit_and_score_isoforest(ds, train_idx, x_inj_norm, c_inj)
        z1d_inj = np.nanmean(np.where(m_inj > 0.5, x_inj_norm**2, np.nan), axis=1)

        y_true = np.concatenate([np.zeros(len(sub_idx)), np.ones(n_inj)])
        model_scores = {
            "MaskedChemAE_chi2": np.concatenate([ae_clean["ae_chi2_dof"], ae_inj["ae_chi2_dof"]]),
            "MaskedChemAE_top3": np.concatenate([ae_clean["ae_top3_z2"], ae_inj["ae_top3_z2"]]),
            "ChemCVAE_elbo": np.concatenate([cvae_clean["cvae_elbo"], cvae_inj["cvae_elbo"]]),
            "Ridge_LOO_chi2": np.concatenate([ridge_clean, ridge_inj]),
            "IsolationForest": np.concatenate([iso_clean, iso_inj]),
            "Baseline_1D_Z2": np.concatenate([z1d_clean, z1d_inj]),
        }

        scen_res: dict[str, dict[str, float]] = {}
        for mname, sc in model_scores.items():
            sc_clean = np.nan_to_num(sc, nan=0.0, posinf=1e6, neginf=-1e6)
            auc = float(roc_auc_score(y_true, sc_clean))
            ap = float(average_precision_score(y_true, sc_clean))
            top100 = int(y_true[np.argsort(sc_clean)[::-1][:100]].sum())
            scen_res[mname] = {"roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "recall_at_100": round(top100 / 100.0, 4)}
        results[scen] = scen_res
        print(f"\n[Benchmark: {scen}]", flush=True)
        for mname, r in scen_res.items():
            print(f"  {mname:20s} | ROC-AUC={r['roc_auc']:.4f} | PR-AUC={r['pr_auc']:.4f} | Prec@100={r['recall_at_100']:.2f}", flush=True)

    return results


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(ROOT / "outputs" / "fgk_full25.parquet")
    # Focus on clean disk-metallicity solar-type dwarfs ([Fe/H] >= -0.6) with >= 10 clean elements
    df = df[df["fe_h"] >= -0.6].copy().reset_index(drop=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    n_tr = int(0.70 * len(df))
    n_va = int(0.15 * len(df))
    train_idx = perm[:n_tr]
    val_idx = perm[n_tr : n_tr + n_va]
    test_idx = perm[n_tr + n_va :]

    ds = prepare_manifold_data(df, train_idx=train_idx, min_coverage=0.15)
    n_obs = ds.mask.sum(axis=1)
    print(f"[Track A] N={len(df):,} quiet FGK dwarfs ([Fe/H]>=-0.6) | D={len(ds.elements)} elements: {ds.elements}", flush=True)
    print(f"          median observed elements/star = {np.median(n_obs):.0f} | train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}", flush=True)

    # 1. Train Masked Heteroscedastic Residual Autoencoder
    ae_model, ae_hist = train_masked_ae(ds, train_idx, val_idx, epochs=35, batch_size=1024, lr=1.5e-3)
    torch.save(ae_model.state_dict(), OUT / "masked_chem_ae.pt")

    # 2. Train Conditional VAE
    cvae_model, cvae_hist = train_cvae(ds, train_idx, val_idx, epochs=30, batch_size=1024, lr=1.5e-3)
    torch.save(cvae_model.state_dict(), OUT / "chem_cvae.pt")

    # 3. Quantitative Injection-Recovery Benchmark on Held-Out Test Split
    bench = run_injection_benchmark(ds, test_idx, ae_model, cvae_model, train_idx)
    (OUT / "benchmark_results.json").write_text(json.dumps({
        "n_stars": int(len(df)),
        "elements": ds.elements,
        "ae_history": ae_hist,
        "cvae_history": cvae_hist,
        "injection_benchmark": bench,
    }, indent=2))

    # 4. Score ALL ~167k quiet FGK dwarfs with exact LOO MaskedChemAE + ChemCVAE!
    print("\n[Track A] Running full-catalog LOO MaskedChemAE + ChemCVAE inference...", flush=True)
    ae_all = score_masked_ae_loo(ae_model, ds.x_norm, ds.mask, ds.ctx_norm)
    cvae_all = score_cvae(cvae_model, ds.x_norm, ds.mask, ds.ctx_norm)

    scored = df[[
        "sobject_id", "gaiadr3_source_id", "ra", "dec", "parallax", "ruwe", "phot_g_mean_mag",
        "teff", "logg", "fe_h", "vsini", "chi2_sp", "snr_px_ccd3",
        "rv_comp_1", "rv_gaia_dr3", "a_li", "flag_a_li", "U_UVW", "V_UVW", "W_UVW", "ecc", "zmax",
    ]].copy()
    scored["n_obs_elem"] = n_obs.astype(int)
    scored["ae_mean_nll"] = ae_all["ae_mean_nll"]
    scored["ae_chi2_dof"] = ae_all["ae_chi2_dof"]
    scored["ae_max_abs_z"] = ae_all["ae_max_abs_z"]
    scored["ae_top3_z2"] = ae_all["ae_top3_z2"]
    scored["cvae_elbo"] = cvae_all["cvae_elbo"]
    scored["cvae_z_norm2"] = cvae_all["cvae_z_norm2"]

    # Record the top-2 most anomalous elements per star with signed LOO Z-score!
    rz = ae_all["resid_z"]
    top1_el, top1_z, top2_el, top2_z = [], [], [], []
    for row in rz:
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) == 0:
            top1_el.append("")
            top1_z.append(np.nan)
            top2_el.append("")
            top2_z.append(np.nan)
            continue
        order = fin[np.argsort(np.abs(row[fin]))[::-1]]
        top1_el.append(ds.elements[order[0]])
        top1_z.append(float(row[order[0]]))
        if len(order) > 1:
            top2_el.append(ds.elements[order[1]])
            top2_z.append(float(row[order[1]]))
        else:
            top2_el.append("")
            top2_z.append(np.nan)
    scored["top1_el"] = top1_el
    scored["top1_z"] = top1_z
    scored["top2_el"] = top2_el
    scored["top2_z"] = top2_z

    # Save per-element residuals for top 200 outliers + full scored summary
    scored.to_parquet(OUT / "fgk_manifold_scores.parquet", index=False)
    # Require >= 14 clean elements for the primary top-anomaly leaderboard
    rich = scored[scored["n_obs_elem"] >= 14].sort_values("ae_top3_z2", ascending=False)
    rich.head(100).to_csv(OUT / "top100_manifold_anomalies.csv", index=False)

    print(f"\n[Track A] Complete in {time.time() - t0:.1f}s! Top 20 Chemical-Manifold Anomalies (n_obs >= 14):", flush=True)
    cols = ["sobject_id", "gaiadr3_source_id", "teff", "logg", "fe_h", "snr_px_ccd3", "n_obs_elem", "ae_chi2_dof", "ae_top3_z2", "top1_el", "top1_z", "top2_el", "top2_z"]
    print(rich[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
