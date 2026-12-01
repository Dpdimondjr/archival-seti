"""Train PyTorch Heteroscedastic SED model on 100 pc FGK stars, fit Dyson blackbodies, and rank excesses."""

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
from sklearn.metrics import roc_auc_score

from dysonir.sed_model import (
    WISE_F0_JY,
    WISE_WAVE_UM,
    compute_gamma_upper_limit,
    fit_dyson_blackbody,
    planck_fnu_ratio,
    train_sed_net,
)

OUT = ROOT / "outputs"


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT / "fgk_100pc_gaia_2mass_allwise.parquet").drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    print(f"[Track B] Loaded {len(df):,} 100 pc Gaia x 2MASS x AllWISE FGK stars", flush=True)

    # Derived optical/NIR features
    df["dist_pc"] = 1000.0 / df["parallax"]
    df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
    df["g_j"] = df["phot_g_mean_mag"] - df["j_m_2mass"]
    df["j_h"] = df["j_m_2mass"] - df["h_m_2mass"]
    df["h_k"] = df["h_m_2mass"] - df["k_m_2mass"]
    df["g_k"] = df["phot_g_mean_mag"] - df["k_m_2mass"]
    df["bp_g"] = df["phot_bp_mean_mag"] - df["phot_g_mean_mag"]
    df["g_rp"] = df["phot_g_mean_mag"] - df["phot_rp_mean_mag"]
    df["pm_tot_masyr"] = np.hypot(df["pmra"], df["pmdec"])

    # Clean 2MASS + optical inputs required for SED prediction
    feat_cols = ["mg", "bp_rp", "bp_g", "g_rp", "g_j", "j_h", "h_k", "g_k"]
    ok_in = np.ones(len(df), dtype=bool)
    for c in feat_cols:
        ok_in &= np.isfinite(df[c].to_numpy(float))
    # Require clean WISE W1/W2/W3 baseline photometry (cc_flags clean in W1-W3, ext_flg == 0, SNR(W3) >= 5)
    cc = df["cc_flags"].fillna("XXXX").astype(str)
    pq = df["ph_qual"].fillna("UUUU").astype(str)
    ok_wise = (
        (cc.str.slice(0, 3) == "000")
        & (df["ext_flg"].fillna(9) == 0)
        & (df["w3snr"].fillna(0) >= 5.0)
        & (df["w3rchi2"].fillna(99) < 3.5)
        & (pq.str.slice(0, 3).isin(["AAA", "AAB", "ABA", "ABB", "BAA", "BAB"]))
        & np.isfinite(df["w1mpro"]) & np.isfinite(df["w2mpro"]) & np.isfinite(df["w3mpro"])
    )
    clean = df[ok_in & ok_wise].copy().reset_index(drop=True)
    print(f"[Track B] Clean WISE-vetted 100 pc FGK sample (cc[0:3]=='000', ext=0, w3snr>=5, w3rchi2<3.5): {len(clean):,}", flush=True)

    # Targets: (G - W1, G - W2, G - W3, G - W4) — positive excess means star is BRIGHTER in WISE than photosphere!
    gmag = clean["phot_g_mean_mag"].to_numpy(float)
    y_mat = np.column_stack([
        gmag - clean["w1mpro"].to_numpy(float),
        gmag - clean["w2mpro"].to_numpy(float),
        gmag - clean["w3mpro"].to_numpy(float),
        gmag - clean["w4mpro"].to_numpy(float),
    ])
    # Mask for valid detections (W4 only where w4snr >= 5 and cc[3]=='0' and w4rchi2 < 3.5!)
    w4_ok = (
        (clean["cc_flags"].astype(str).str.slice(3, 4) == "0")
        & (clean["w4snr"].fillna(0) >= 5.0)
        & (clean["w4rchi2"].fillna(99) < 3.5)
        & np.isfinite(clean["w4mpro"])
    ).to_numpy(bool)
    m_mat = np.ones_like(y_mat, dtype=np.float32)
    m_mat[:, 3] = w4_ok.astype(np.float32)
    y_mat[~np.isfinite(y_mat)] = 0.0

    # Standardize inputs
    x_raw = clean[feat_cols].to_numpy(float)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(clean))
    n_tr = int(0.75 * len(clean))
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]
    x_mean = x_raw[tr_idx].mean(axis=0)
    x_std = np.maximum(x_raw[tr_idx].std(axis=0), 1e-4)
    x_norm = ((x_raw - x_mean) / x_std).astype(np.float32)

    # Train PyTorch Heteroscedastic SED Predictor
    model, hist = train_sed_net(x_norm[tr_idx], y_mat[tr_idx], m_mat[tr_idx], x_norm[va_idx], y_mat[va_idx], m_mat[va_idx], epochs=40)
    torch.save(model.state_dict(), OUT / "sed_net.pt")

    # Predict photospheric (G-W1..W4) and model uncertainty across ALL clean stars
    model.eval()
    with torch.no_grad():
        mu_all, lv_all = model(torch.from_numpy(x_norm))
        pred_gw = mu_all.numpy()
        sig_mod = np.exp(0.5 * lv_all.numpy())

    # Convert predicted (G - Wk) -> predicted photospheric Wk magnitudes!
    pred_w = gmag[:, None] - pred_gw
    obs_w = np.column_stack([
        clean["w1mpro"].to_numpy(float),
        clean["w2mpro"].to_numpy(float),
        clean["w3mpro"].to_numpy(float),
        np.where(w4_ok, clean["w4mpro"].to_numpy(float), np.nan),
    ])
    obs_err = np.column_stack([
        clean["w1sigmpro"].fillna(0.03).to_numpy(float),
        clean["w2sigmpro"].fillna(0.03).to_numpy(float),
        clean["w3sigmpro"].fillna(0.05).to_numpy(float),
        np.where(w4_ok, clean["w4sigmpro"].fillna(0.15).to_numpy(float), np.nan),
    ])
    # Total uncertainty per band = quadrature sum of WISE formal error + learned neural photospheric scatter
    tot_err = np.hypot(obs_err, sig_mod)

    # Positive excess in mag = (pred_W - obs_W) > 0 (brighter than predicted photosphere!)
    ex_mag = pred_w - obs_w
    z_band = ex_mag / np.maximum(tot_err, 0.02)

    clean["pred_w1"], clean["pred_w2"], clean["pred_w3"], clean["pred_w4"] = pred_w.T
    clean["ex_w1_mag"], clean["ex_w2_mag"], clean["ex_w3_mag"], clean["ex_w4_mag"] = ex_mag.T
    clean["z_w1"], clean["z_w2"], clean["z_w3"], clean["z_w4"] = z_band.T
    clean["w4_clean"] = w4_ok

    # Empirical calibration check on validation split
    print("\n[Track B] Validation Photospheric Residual Scatter (mag):", flush=True)
    for k, bname in enumerate(["W1", "W2", "W3", "W4"]):
        mv = m_mat[va_idx, k] > 0.5
        if mv.sum() > 20:
            r = ex_mag[va_idx[mv], k]
            mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
            print(f"  {bname}: N_val={int(mv.sum()):6,d} | median={np.median(r):+.4f} mag | MAD_sig={mad:.4f} mag | learned_sig={np.median(sig_mod[va_idx[mv], k]):.4f} mag", flush=True)

    # Synthetic Dyson injection-recovery ROC-AUC benchmark on validation split (T_w=300 K, gamma=0.005 & 0.01)
    bench = {}
    teff_va = clean.loc[va_idx, "teff_gspphot"].fillna(5500.0).to_numpy(float)
    for tw_inj, g_inj in [(300.0, 0.003), (300.0, 0.010), (200.0, 0.010), (450.0, 0.005)]:
        n_test = min(4000, len(va_idx))
        sub_i = va_idx[:n_test]
        z_clean = np.nanmax(np.column_stack([z_band[sub_i, 2], np.nan_to_num(z_band[sub_i, 3], nan=-99.0)]), axis=1)
        z_inj = []
        for idx_s in sub_i[:500]:
            ts = float(clean.loc[idx_s, "teff_gspphot"]) if np.isfinite(clean.loc[idx_s, "teff_gspphot"]) else 5500.0
            fp = WISE_F0_JY * (10.0 ** (-0.4 * pred_w[idx_s]))
            fe = g_inj * fp * ((ts / tw_inj) ** 4) * (planck_fnu_ratio(WISE_WAVE_UM, tw_inj) / planck_fnu_ratio(WISE_WAVE_UM, ts))
            w_new = -2.5 * np.log10((WISE_F0_JY * (10.0 ** (-0.4 * obs_w[idx_s])) + fe) / WISE_F0_JY)
            zb = (pred_w[idx_s] - w_new) / np.maximum(tot_err[idx_s], 0.02)
            z_inj.append(max(zb[2], zb[3] if np.isfinite(zb[3]) else -99.0))
        y_t = np.concatenate([np.zeros(n_test), np.ones(len(z_inj))])
        s_t = np.concatenate([z_clean, np.asarray(z_inj)])
        bench[f"T{int(tw_inj)}K_g{g_inj:.3f}"] = {
            "roc_auc": round(float(roc_auc_score(y_t, s_t)), 4),
            "rec_at_5sig": round(float((np.asarray(z_inj) >= 5.0).mean()), 4),
        }
        print(f"  [Injection T={int(tw_inj)}K, gamma={g_inj:.3f}] ROC-AUC={bench[f'T{int(tw_inj)}K_g{g_inj:.3f}']['roc_auc']:.4f} | Recall@5sig={bench[f'T{int(tw_inj)}K_g{g_inj:.3f}']['rec_at_5sig']:.3f}", flush=True)

    # Fit physical Dyson blackbody model on ALL candidates with z_w3 >= 4.0 OR z_w4 >= 4.0!
    cand_mask = (clean["z_w3"] >= 4.0) | (clean["z_w4"].fillna(-99) >= 4.0)
    cands = clean[cand_mask].copy().reset_index(drop=True)
    print(f"\n[Track B] Fitting two-component Dyson blackbody to {len(cands):,} candidates (Z_W3>=4 or Z_W4>=4)...", flush=True)

    fit_rows = []
    for i, r in cands.iterrows():
        idx_orig = clean.index[cand_mask][i]
        ts = float(r["teff_gspphot"]) if np.isfinite(r["teff_gspphot"]) else 5500.0
        fit = fit_dyson_blackbody(obs_w[idx_orig], pred_w[idx_orig], tot_err[idx_orig], teff_star_k=ts)
        fit_rows.append(fit)
    fit_df = pd.DataFrame(fit_rows)
    cands = pd.concat([cands, fit_df], axis=1)
    cands = cands.sort_values("dyson_z", ascending=False).reset_index(drop=True)

    # Compute median 5-sigma covering-fraction upper limits across the entire 100 pc FGK sample vs T_waste!
    t_grid = [150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0]
    sample_idx = rng.choice(len(clean), size=min(3000, len(clean)), replace=False)
    lim_curve = {}
    for tw in t_grid:
        lims = []
        for idx_s in sample_idx:
            ts = float(clean.loc[idx_s, "teff_gspphot"]) if np.isfinite(clean.loc[idx_s, "teff_gspphot"]) else 5500.0
            lims.append(compute_gamma_upper_limit(pred_w[idx_s], tot_err[idx_s], teff_star_k=ts, t_waste_k=tw, n_sigma=5.0))
        a = np.asarray(lims, float)
        lim_curve[str(int(tw))] = {
            "median_gamma_5sig": float(np.nanmedian(a)),
            "p10_gamma_5sig": float(np.nanpercentile(a, 10)),
            "p90_gamma_5sig": float(np.nanpercentile(a, 90)),
        }

    clean.to_parquet(OUT / "fgk_100pc_sed_scored.parquet", index=False)
    cands.to_parquet(OUT / "dyson_candidates_raw.parquet", index=False)
    cands.head(200).to_csv(OUT / "dyson_candidates_top200.csv", index=False)
    (OUT / "dyson_summary.json").write_text(json.dumps({
        "n_total_matched": int(len(df)),
        "n_clean_fgk": int(len(clean)),
        "n_w4_clean": int(w4_ok.sum()),
        "n_cands_z4": int(len(cands)),
        "n_cands_z5": int((cands["dyson_z"] >= 5.0).sum()),
        "sed_history": hist,
        "injection_benchmark": bench,
        "gamma_5sig_limits": lim_curve,
    }, indent=2))

    print(f"[Track B] Complete in {time.time() - t0:.1f}s! Candidates with dyson_z >= 5.0: {int((cands['dyson_z'] >= 5.0).sum())}", flush=True)
    cols = ["source_id", "dist_pc", "mg", "bp_rp", "pm_tot_masyr", "ex_w3_mag", "z_w3", "ex_w4_mag", "z_w4", "dyson_t_k", "dyson_gamma", "dyson_z"]
    print(cands[cols].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
