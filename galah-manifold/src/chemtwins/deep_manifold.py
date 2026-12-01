"""Self-supervised PyTorch chemical-manifold anomaly detection (Masked Heteroscedastic AE + cVAE + Baselines)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

ELEMENTS_ALL = [
    "c", "o", "na", "mg", "al", "si", "k", "ca", "sc", "ti",
    "v", "cr", "mn", "co", "ni", "cu", "zn",
    "rb", "y", "zr", "ba", "la", "ce", "nd", "sm",
]


@dataclass
class ManifoldDataset:
    elements: list[str]
    x_raw: np.ndarray        # (N, D) raw [X/Fe], NaN where missing/flagged
    x_norm: np.ndarray       # (N, D) standardized, 0 where missing
    mask: np.ndarray         # (N, D) float32 1.0 where observed (flag==0), 0.0 otherwise
    ctx_norm: np.ndarray     # (N, 3) standardized [Teff, logg, Fe/H]
    med: np.ndarray          # (D,) training median
    scale: np.ndarray        # (D,) training robust std (1.4826 * MAD)
    ctx_mean: np.ndarray     # (3,)
    ctx_std: np.ndarray      # (3,)


def prepare_manifold_data(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    min_coverage: float = 0.15,
    elements: list[str] | None = None,
) -> ManifoldDataset:
    """Build masked standardized abundance matrix using ONLY train_idx for scaling (zero leakage)."""
    if elements is None:
        chosen = []
        for el in ELEMENTS_ALL:
            vc, fc = f"{el}_fe", f"flag_{el}_fe"
            if vc in df.columns and fc in df.columns:
                cov = float(((df[fc].to_numpy(float) == 0) & np.isfinite(df[vc].to_numpy(float))).mean())
                if cov >= min_coverage:
                    chosen.append(el)
        elements = chosen

    n = len(df)
    d = len(elements)
    x_raw = np.full((n, d), np.nan, dtype=np.float32)
    mask = np.zeros((n, d), dtype=np.float32)

    for j, el in enumerate(elements):
        v = df[f"{el}_fe"].to_numpy(float)
        fl = df[f"flag_{el}_fe"].to_numpy(float)
        ok = np.isfinite(v) & (fl == 0)
        x_raw[ok, j] = v[ok].astype(np.float32)
        mask[ok, j] = 1.0

    # Fit robust location & scale on training split ONLY
    med = np.zeros(d, dtype=np.float32)
    scale = np.ones(d, dtype=np.float32)
    for j in range(d):
        tr_vals = x_raw[train_idx, j]
        tr_vals = tr_vals[np.isfinite(tr_vals)]
        m = float(np.median(tr_vals))
        s = max(1.4826 * float(np.median(np.abs(tr_vals - m))), 0.03)
        med[j] = m
        scale[j] = s

    x_norm = np.where(mask > 0.5, (x_raw - med[None, :]) / scale[None, :], 0.0).astype(np.float32)

    ctx = np.column_stack([
        df["teff"].to_numpy(float),
        df["logg"].to_numpy(float),
        df["fe_h"].to_numpy(float),
    ]).astype(np.float32)
    ctx_mean = ctx[train_idx].mean(axis=0)
    ctx_std = np.maximum(ctx[train_idx].std(axis=0), 1e-4)
    ctx_norm = ((ctx - ctx_mean[None, :]) / ctx_std[None, :]).astype(np.float32)

    return ManifoldDataset(
        elements=elements,
        x_raw=x_raw,
        x_norm=x_norm,
        mask=mask,
        ctx_norm=ctx_norm,
        med=med,
        scale=scale,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
    )


class ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.Dropout(dropout),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(h)


class MaskedChemAE(nn.Module):
    """Self-supervised Masked Heteroscedastic Residual Autoencoder on the D-element chemical manifold."""

    def __init__(self, n_elem: int, n_ctx: int = 3, width: int = 192, latent: int = 8) -> None:
        super().__init__()
        self.n_elem = n_elem
        in_dim = 2 * n_elem + n_ctx
        self.enc_in = nn.Linear(in_dim, width)
        self.enc_b1 = ResBlock(width)
        self.enc_b2 = ResBlock(width)
        self.to_z = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, latent))

        self.dec_in = nn.Linear(latent + n_ctx, width)
        self.dec_b1 = ResBlock(width)
        self.dec_b2 = ResBlock(width)
        self.out_mu = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, n_elem))
        self.out_logvar = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, n_elem))

    def forward(self, x_in: torch.Tensor, mask_in: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc_in(torch.cat([x_in * mask_in, mask_in, ctx], dim=-1))
        h = self.enc_b2(self.enc_b1(h))
        z = self.to_z(h)
        d = self.dec_in(torch.cat([z, ctx], dim=-1))
        d = self.dec_b2(self.dec_b1(d))
        mu = self.out_mu(d)
        logvar = torch.clamp(self.out_logvar(d), -4.5, 2.0)
        return mu, logvar, z


class ChemCVAE(nn.Module):
    """Conditional Variational Autoencoder conditioned on (Teff, logg, [Fe/H])."""

    def __init__(self, n_elem: int, n_ctx: int = 3, width: int = 160, latent: int = 6) -> None:
        super().__init__()
        self.n_elem = n_elem
        self.latent = latent
        self.enc = nn.Sequential(
            nn.Linear(2 * n_elem + n_ctx, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            ResBlock(width, dropout=0.05),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.z_mu = nn.Linear(width, latent)
        self.z_logvar = nn.Linear(width, latent)

        self.dec = nn.Sequential(
            nn.Linear(latent + n_ctx, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            ResBlock(width, dropout=0.05),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.out_mu = nn.Linear(width, n_elem)
        self.out_logvar = nn.Linear(width, n_elem)

    def forward(self, x_in: torch.Tensor, mask_in: torch.Tensor, ctx: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(torch.cat([x_in * mask_in, mask_in, ctx], dim=-1))
        z_mu = self.z_mu(h)
        z_lv = torch.clamp(self.z_logvar(h), -6.0, 2.0)
        if sample:
            z = z_mu + torch.exp(0.5 * z_lv) * torch.randn_like(z_mu)
        else:
            z = z_mu
        d = self.dec(torch.cat([z, ctx], dim=-1))
        mu = self.out_mu(d)
        logvar = torch.clamp(self.out_logvar(d), -4.5, 2.0)
        return mu, logvar, z_mu, z_lv


def train_masked_ae(
    ds: ManifoldDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    mask_prob: float = 0.25,
    seed: int = 42,
) -> tuple[MaskedChemAE, list[dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MaskedChemAE(n_elem=len(ds.elements))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr = torch.from_numpy(ds.x_norm[train_idx])
    m_tr = torch.from_numpy(ds.mask[train_idx])
    c_tr = torch.from_numpy(ds.ctx_norm[train_idx])

    x_va = torch.from_numpy(ds.x_norm[val_idx])
    m_va = torch.from_numpy(ds.mask[val_idx])
    c_va = torch.from_numpy(ds.ctx_norm[val_idx])

    history: list[dict[str, float]] = []
    n_tr = len(train_idx)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for i in range(0, n_tr, batch_size):
            b = perm[i : i + batch_size]
            xb, mb, cb = x_tr[b], m_tr[b], c_tr[b]
            # Randomly drop ~25% of observed elements to force genuine cross-element learning
            drop = (torch.rand_like(mb) < mask_prob).float() * mb
            m_in = mb - drop
            mu, lv, _ = model(xb, m_in, cb)
            nll = 0.5 * (lv + ((xb - mu) ** 2) * torch.exp(-lv))
            # 2.5x weight on masked-out elements, 0.5x on visible elements
            w = 2.5 * drop + 0.5 * m_in
            loss = (nll * w).sum() / torch.clamp(w.sum(), min=1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        sched.step()

        # Validation on deterministic 25% random mask
        model.eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(1234)
            drop_v = (torch.rand(m_va.shape, generator=g) < mask_prob).float() * m_va
            mu_v, lv_v, _ = model(x_va, m_va - drop_v, c_va)
            nll_v = 0.5 * (lv_v + ((x_va - mu_v) ** 2) * torch.exp(-lv_v))
            val_masked_nll = float((nll_v * drop_v).sum() / torch.clamp(drop_v.sum(), min=1.0))
            val_rmse = float(torch.sqrt((((x_va - mu_v) ** 2) * drop_v).sum() / torch.clamp(drop_v.sum(), min=1.0)))

        history.append({"epoch": ep, "train_loss": tr_loss_sum / max(n_batches, 1), "val_masked_nll": val_masked_nll, "val_masked_rmse_sig": val_rmse})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [MaskedChemAE] ep {ep:2d}/{epochs} | train_loss={history[-1]['train_loss']:.4f} | val_masked_nll={val_masked_nll:.4f} | val_rmse={val_rmse:.3f} sig", flush=True)

    return model, history


@torch.no_grad()
def score_masked_ae_loo(
    model: MaskedChemAE,
    x_norm: np.ndarray,
    mask: np.ndarray,
    ctx_norm: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Exact leave-one-element-out (LOO) masked inference across all N stars and D elements.

    For each element j in 0..D-1, masks out element j and predicts (mu_j, sigma_j) from the other D-1
    elements + (Teff, logg, [Fe/H]). Returns per-element Z residuals (N, D) and star-level scores!
    """
    model.eval()
    n, d = x_norm.shape
    pred_mu = np.zeros((n, d), dtype=np.float32)
    pred_sig = np.ones((n, d), dtype=np.float32)

    for j in range(d):
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(x_norm[i : i + batch_size])
            mb = torch.from_numpy(mask[i : i + batch_size]).clone()
            cb = torch.from_numpy(ctx_norm[i : i + batch_size])
            mb[:, j] = 0.0
            mu, lv, _ = model(xb, mb, cb)
            pred_mu[i : i + batch_size, j] = mu[:, j].numpy()
            pred_sig[i : i + batch_size, j] = np.exp(0.5 * lv[:, j].numpy())

    resid_z = np.where(mask > 0.5, (x_norm - pred_mu) / np.maximum(pred_sig, 0.1), np.nan)
    nll_mat = np.where(mask > 0.5, 0.5 * (2.0 * np.log(np.maximum(pred_sig, 0.1)) + resid_z**2), np.nan)

    with np.errstate(all="ignore"):
        mean_nll = np.nanmean(nll_mat, axis=1)
        chi2_dof = np.nanmean(resid_z**2, axis=1)
        max_abs_z = np.nanmax(np.abs(resid_z), axis=1)
        # Top-3 squared Z mean: very sensitive to multi-element correlation breaks!
        sorted_z2 = np.sort(np.where(np.isfinite(resid_z), resid_z**2, -1.0), axis=1)[:, ::-1]
        top3_z2 = np.mean(np.maximum(sorted_z2[:, :3], 0.0), axis=1)

    return {
        "pred_mu": pred_mu,
        "pred_sig": pred_sig,
        "resid_z": resid_z,
        "ae_mean_nll": mean_nll,
        "ae_chi2_dof": chi2_dof,
        "ae_max_abs_z": max_abs_z,
        "ae_top3_z2": top3_z2,
    }


def train_cvae(
    ds: ManifoldDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    seed: int = 43,
) -> tuple[ChemCVAE, list[dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ChemCVAE(n_elem=len(ds.elements))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr = torch.from_numpy(ds.x_norm[train_idx])
    m_tr = torch.from_numpy(ds.mask[train_idx])
    c_tr = torch.from_numpy(ds.ctx_norm[train_idx])
    x_va = torch.from_numpy(ds.x_norm[val_idx])
    m_va = torch.from_numpy(ds.mask[val_idx])
    c_va = torch.from_numpy(ds.ctx_norm[val_idx])

    history: list[dict[str, float]] = []
    n_tr = len(train_idx)

    for ep in range(1, epochs + 1):
        model.train()
        beta = min(0.5, 0.5 * ep / 10.0)
        perm = torch.randperm(n_tr)
        loss_sum = 0.0
        nb = 0
        for i in range(0, n_tr, batch_size):
            b = perm[i : i + batch_size]
            xb, mb, cb = x_tr[b], m_tr[b], c_tr[b]
            mu, lv, z_mu, z_lv = model(xb, mb, cb, sample=True)
            recon = (0.5 * (lv + ((xb - mu) ** 2) * torch.exp(-lv)) * mb).sum(dim=1) / torch.clamp(mb.sum(dim=1), min=1.0)
            kl = -0.5 * torch.mean(1.0 + z_lv - z_mu**2 - torch.exp(z_lv), dim=1)
            loss = torch.mean(recon + beta * kl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            mu_v, lv_v, z_mu_v, z_lv_v = model(x_va, m_va, c_va, sample=False)
            recon_v = float(((0.5 * (lv_v + ((x_va - mu_v) ** 2) * torch.exp(-lv_v)) * m_va).sum() / torch.clamp(m_va.sum(), min=1.0)).item())
        history.append({"epoch": ep, "train_elbo": loss_sum / max(nb, 1), "val_recon_nll": recon_v})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [ChemCVAE]     ep {ep:2d}/{epochs} | train_elbo={history[-1]['train_elbo']:.4f} | val_recon_nll={recon_v:.4f}", flush=True)

    return model, history


@torch.no_grad()
def score_cvae(
    model: ChemCVAE,
    x_norm: np.ndarray,
    mask: np.ndarray,
    ctx_norm: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(x_norm)
    elbo = np.zeros(n, dtype=np.float32)
    z_norm2 = np.zeros(n, dtype=np.float32)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(x_norm[i : i + batch_size])
        mb = torch.from_numpy(mask[i : i + batch_size])
        cb = torch.from_numpy(ctx_norm[i : i + batch_size])
        mu, lv, z_mu, z_lv = model(xb, mb, cb, sample=False)
        recon = (0.5 * (lv + ((xb - mu) ** 2) * torch.exp(-lv)) * mb).sum(dim=1) / torch.clamp(mb.sum(dim=1), min=1.0)
        kl = -0.5 * torch.mean(1.0 + z_lv - z_mu**2 - torch.exp(z_lv), dim=1)
        elbo[i : i + batch_size] = (recon + 0.5 * kl).numpy()
        z_norm2[i : i + batch_size] = torch.mean(z_mu**2, dim=1).numpy()
    return {"cvae_elbo": elbo, "cvae_z_norm2": z_norm2}


def fit_and_score_ridge_loo(
    ds: ManifoldDataset,
    train_idx: np.ndarray,
    x_eval: np.ndarray,
    mask_eval: np.ndarray,
    ctx_eval: np.ndarray,
) -> np.ndarray:
    """Linear Ridge leave-one-element-out baseline (measures nonlinear gain of PyTorch AE!)."""
    d = len(ds.elements)
    n_ev = len(x_eval)
    resid_z = np.full((n_ev, d), np.nan, dtype=np.float32)
    x_tr_full = np.hstack([ds.x_norm[train_idx], ds.ctx_norm[train_idx]])
    x_ev_full = np.hstack([x_eval, ctx_eval])

    for j in range(d):
        obs_tr = ds.mask[train_idx, j] > 0.5
        if int(obs_tr.sum()) < 50:
            continue
        cols = [k for k in range(d + 3) if k != j]
        reg = Ridge(alpha=10.0)
        reg.fit(x_tr_full[obs_tr][:, cols], ds.x_norm[train_idx[obs_tr], j])
        tr_pred = reg.predict(x_tr_full[obs_tr][:, cols])
        tr_res = ds.x_norm[train_idx[obs_tr], j] - tr_pred
        sig_j = max(1.4826 * float(np.median(np.abs(tr_res - np.median(tr_res)))), 0.15)
        ev_pred = reg.predict(x_ev_full[:, cols])
        obs_ev = mask_eval[:, j] > 0.5
        resid_z[obs_ev, j] = (x_eval[obs_ev, j] - ev_pred[obs_ev]) / sig_j

    with np.errstate(all="ignore"):
        return np.nanmean(resid_z**2, axis=1)


def fit_and_score_isoforest(
    ds: ManifoldDataset,
    train_idx: np.ndarray,
    x_eval: np.ndarray,
    ctx_eval: np.ndarray,
    seed: int = 44,
) -> np.ndarray:
    """scikit-learn Isolation Forest baseline on standardized abundances + stellar context."""
    clf = IsolationForest(n_estimators=200, max_samples=2048, random_state=seed, n_jobs=-1)
    clf.fit(np.hstack([ds.x_norm[train_idx], ds.ctx_norm[train_idx]]))
    return -clf.score_samples(np.hstack([x_eval, ctx_eval]))
