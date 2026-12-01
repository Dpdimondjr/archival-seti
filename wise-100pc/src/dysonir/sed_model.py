"""PyTorch Heteroscedastic Photometric SED Predictor + Physical Two-Component Dyson/Blackbody Fitter."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# Exact WISE Vega zero-point fluxes F_nu0 (Jy) & effective wavelengths (um) (Jarrett et al. 2011)
WISE_WAVE_UM = np.array([3.3526, 4.6028, 11.5608, 22.0883], dtype=np.float64)
WISE_F0_JY = np.array([309.540, 171.787, 31.674, 8.363], dtype=np.float64)
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23


def planck_fnu_ratio(wave_um: np.ndarray, t_k: float) -> np.ndarray:
    """Normalized Planck B_nu(lambda, T) shape (W m^-2 Hz^-1 sr^-1)."""
    lam = wave_um * 1e-6
    nu = C_LIGHT / lam
    x = np.clip((H_PLANCK * nu) / (K_BOLTZ * max(t_k, 10.0)), 1e-6, 700.0)
    return (2.0 * H_PLANCK * (nu**3) / (C_LIGHT**2)) / np.expm1(x)


def fit_dyson_blackbody(
    w_obs_mag: np.ndarray,
    w_pred_mag: np.ndarray,
    w_err_mag: np.ndarray,
    teff_star_k: float,
    t_grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Fit a physical two-component Star + Waste-Heat Blackbody model to observed WISE W1-W4 magnitudes.

    For a Dyson swarm / warm dust shell with covering fraction gamma and equilibrium waste temperature T_w:
        L_waste = gamma * L_star  =>  F_waste(nu) / F_star(nu) = gamma * (T_star / T_w)^4 * B_nu(T_w) / B_nu(T_star)
    Equivalently, the excess flux in band k is:
        delta_F_k = F_obs_k - F_phot_k = gamma * F_phot_k * (T_star / T_w)^4 * [B_nu(nu_k, T_w) / B_nu(nu_k, T_star)]
    """
    if t_grid is None:
        t_grid = np.linspace(120.0, 700.0, 59)  # 10 K steps

    valid = np.isfinite(w_obs_mag) & np.isfinite(w_pred_mag) & np.isfinite(w_err_mag) & (w_err_mag > 0)
    if int(valid.sum()) < 3:
        return {"dyson_t_k": np.nan, "dyson_gamma": np.nan, "dyson_gamma_err": np.nan, "dyson_z": np.nan, "dyson_chi2_null": np.nan, "dyson_chi2_best": np.nan, "dyson_delta_chi2": np.nan}

    f_obs = WISE_F0_JY * (10.0 ** (-0.4 * w_obs_mag))
    f_phot = WISE_F0_JY * (10.0 ** (-0.4 * w_pred_mag))
    sig_f = f_obs * (np.log(10.0) / 2.5) * w_err_mag

    df = (f_obs - f_phot)[valid]
    sf = sig_f[valid]
    chi2_null = float(np.sum((df / sf) ** 2))

    t_star = float(teff_star_k) if np.isfinite(teff_star_k) and 2800 <= teff_star_k <= 9000 else 5500.0
    b_star = planck_fnu_ratio(WISE_WAVE_UM, t_star)[valid]

    best_chi2 = chi2_null
    best_t = np.nan
    best_gamma = 0.0
    best_gerr = np.nan

    for tw in t_grid:
        b_w = planck_fnu_ratio(WISE_WAVE_UM, float(tw))[valid]
        # Unit-gamma template flux in Jy across valid bands
        tmpl = f_phot[valid] * ((t_star / float(tw)) ** 4) * (b_w / np.maximum(b_star, 1e-30))
        w = 1.0 / (sf**2)
        denom = float(np.sum(w * tmpl * tmpl))
        if denom <= 1e-30:
            continue
        gamma_hat = max(0.0, float(np.sum(w * tmpl * df)) / denom)
        chi2 = float(np.sum(w * (df - gamma_hat * tmpl) ** 2))
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_t = float(tw)
            best_gamma = gamma_hat
            best_gerr = float(1.0 / np.sqrt(denom))

    dchi2 = max(0.0, chi2_null - best_chi2)
    return {
        "dyson_t_k": best_t,
        "dyson_gamma": best_gamma,
        "dyson_gamma_err": best_gerr,
        "dyson_z": float(np.sqrt(dchi2)),
        "dyson_chi2_null": chi2_null,
        "dyson_chi2_best": best_chi2,
        "dyson_delta_chi2": dchi2,
    }


def compute_gamma_upper_limit(
    w_pred_mag: np.ndarray,
    w_err_mag: np.ndarray,
    teff_star_k: float,
    t_waste_k: float,
    n_sigma: float = 5.0,
) -> float:
    """Exact n-sigma minimum detectable Dyson covering fraction gamma(T_waste) for a star."""
    valid = np.isfinite(w_pred_mag) & np.isfinite(w_err_mag) & (w_err_mag > 0)
    if int(valid.sum()) < 2:
        return np.nan
    f_phot = WISE_F0_JY * (10.0 ** (-0.4 * w_pred_mag))
    sig_f = f_phot * (np.log(10.0) / 2.5) * w_err_mag
    b_star = planck_fnu_ratio(WISE_WAVE_UM, teff_star_k)[valid]
    b_w = planck_fnu_ratio(WISE_WAVE_UM, t_waste_k)[valid]
    tmpl = f_phot[valid] * ((teff_star_k / t_waste_k) ** 4) * (b_w / np.maximum(b_star, 1e-30))
    fisher = float(np.sum((tmpl / sig_f[valid]) ** 2))
    if fisher <= 1e-30:
        return np.nan
    return float(n_sigma / np.sqrt(fisher))


class HeteroscedasticSEDNet(nn.Module):
    """PyTorch MLP predicting photospheric (G-W1, G-W2, G-W3, G-W4) colors & uncertainties from Gaia+2MASS."""

    def __init__(self, in_dim: int, out_dim: int = 4, width: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.mu = nn.Linear(width, out_dim)
        self.logvar = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), torch.clamp(self.logvar(h), -8.0, 1.5)


def train_sed_net(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[HeteroscedasticSEDNet, list[dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HeteroscedasticSEDNet(in_dim=x_tr.shape[1], out_dim=y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.from_numpy(x_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    mt = torch.from_numpy(m_tr.astype(np.float32))
    xv = torch.from_numpy(x_va.astype(np.float32))
    yv = torch.from_numpy(y_va.astype(np.float32))
    mv = torch.from_numpy(m_va.astype(np.float32))

    hist: list[dict[str, float]] = []
    n_tr = len(xt)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        lsum, nb = 0.0, 0
        for i in range(0, n_tr, batch_size):
            b = perm[i : i + batch_size]
            mu, lv = model(xt[b])
            # Huber-stabilized Gaussian NLL so rare real excess stars don't inflate predicted variance!
            diff = torch.clamp(yt[b] - mu, -1.5, 1.5)
            nll = 0.5 * (lv + (diff**2) * torch.exp(-lv))
            loss = (nll * mt[b]).sum() / torch.clamp(mt[b].sum(), min=1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            mu_v, lv_v = model(xv)
            nll_v = float((0.5 * (lv_v + ((yv - mu_v) ** 2) * torch.exp(-lv_v)) * mv).sum() / torch.clamp(mv.sum(), min=1.0))
            mae_w3 = float((torch.abs(yv[:, 2] - mu_v[:, 2]) * mv[:, 2]).sum() / torch.clamp(mv[:, 2].sum(), min=1.0))
        hist.append({"epoch": ep, "train_nll": lsum / max(nb, 1), "val_nll": nll_v, "val_mae_w3_mag": mae_w3})
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [SEDNet] ep {ep:2d}/{epochs} | train_nll={hist[-1]['train_nll']:.4f} | val_nll={nll_v:.4f} | val_MAE(G-W3)={mae_w3:.4f} mag", flush=True)

    return model, hist
