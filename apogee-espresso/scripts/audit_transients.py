"""Forensic raw-FITS inspection of the top isolated Mode C single-epoch laser candidates."""

from __future__ import annotations

import io
import os
from pathlib import Path
import requests

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lasertomo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

from lasertomo.eso import ESO_DATA_PORTAL, query_spectra_near

C_KMS = 299792.458


def _get_fits(dp_id: str) -> dict:
    r = requests.get(f"{ESO_DATA_PORTAL}/{dp_id}", timeout=120)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hdul:
        h0 = hdul[0].header
        d = hdul[1].data
        cols = set(d.columns.names)
        w = np.asarray(d["WAVE"][0] if d["WAVE"].ndim > 1 else d["WAVE"], dtype=np.float64)
        f = np.asarray(d["FLUX"][0] if d["FLUX"].ndim > 1 else d["FLUX"], dtype=np.float64)
        e = np.asarray(d["ERR"][0] if d["ERR"].ndim > 1 else d["ERR"], dtype=np.float64) if "ERR" in cols else np.full_like(f, np.nan)
        q = np.asarray(d["QUAL"][0] if d["QUAL"].ndim > 1 else d["QUAL"], dtype=np.int32) if "QUAL" in cols else np.zeros(len(w), dtype=np.int32)
        bjd = float(h0.get("ESO QC BJD", h0.get("ESO DRS BJD", float(h0.get("MJD-OBS", np.nan)) + 2400000.5)))
        berv = float(h0.get("ESO QC BERV", h0.get("ESO DRS BERV", np.nan)))
        return {
            "dp_id": dp_id,
            "wave": w,
            "flux": f,
            "err": e,
            "qual": q,
            "bjd": bjd,
            "berv": berv,
            "date_obs": str(h0.get("DATE-OBS", ""))[:19],
            "exptime": float(h0.get("EXPTIME", np.nan)),
            "raw_catg": str(h0.get("ESO PRO REC1 RAW1 CATG", h0.get("ESO INS MODE", ""))),
            "procsoft": str(h0.get("PROCSOFT", "")),
        }


def inspect_shortlist(shortlist: pd.DataFrame, planets: pd.DataFrame, out_png: Path, title_prefix: str) -> pd.DataFrame:
    n = len(shortlist)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.8 * n), squeeze=False)
    audit_rows: list[dict] = []

    for idx_row, (_, cand) in enumerate(shortlist.iterrows()):
        host = str(cand["hostname"])
        coll = str(cand["collection"])
        bjd_target = float(cand["bjd"])
        w0 = float(cand["wave_bary_A"])
        z_tr = float(cand["z_transient"])

        prow = planets[planets["hostname"] == host].iloc[0]
        df = query_spectra_near(float(prow["ra"]), float(prow["dec"]), collection=coll, radius_arcsec=120.0)
        # Match target epoch by t_min + 2400000.5 closest to bjd_target
        df["bjd_approx"] = df["t_min"] + 2400000.5
        df["dt"] = np.abs(df["bjd_approx"] - bjd_target)
        df = df.sort_values("dt").reset_index(drop=True)

        target_dp = str(df.iloc[0]["dp_id"])
        # Pick 2 bracketing comparison epochs (at least 0.2 days away, highest SNR among nearest 10)
        others = df[df["dt"] > 0.2].head(10).sort_values("snr", ascending=False)
        comp_dps = others["dp_id"].head(2).tolist()

        tgt = _get_fits(target_dp)
        comps = [_get_fits(dp) for dp in comp_dps]

        # Interpolate comparison spectra onto target wave grid in +-3.0 A window
        win_wide = (tgt["wave"] >= w0 - 3.0) & (tgt["wave"] <= w0 + 3.0)
        ww = tgt["wave"][win_wide]
        fw = tgt["flux"][win_wide]
        ew = tgt["err"][win_wide]
        qw = tgt["qual"][win_wide]

        comp_interp = []
        for c in comps:
            fc = np.interp(ww, c["wave"], np.where(np.isfinite(c["flux"]), c["flux"], np.nan))
            # Scale comparison to match target median in +-3 A excluding +-0.3 A around w0
            bg = np.abs(ww - w0) > 0.3
            med_t = float(np.nanmedian(fw[bg]))
            med_c = float(np.nanmedian(fc[bg]))
            sc = (med_t / med_c) if (np.isfinite(med_t) and np.isfinite(med_c) and abs(med_c) > 0) else 1.0
            comp_interp.append(fc * sc)
        ref_f = np.nanmedian(np.vstack(comp_interp), axis=0) if comp_interp else np.full_like(fw, np.nanmedian(fw))
        diff = fw - ref_f

        # Measure forensic metrics inside +-0.25 A and +-3.0 A
        bg_mask = np.abs(ww - w0) > 0.35
        mad_bg = float(1.4826 * np.nanmedian(np.abs(diff[bg_mask] - np.nanmedian(diff[bg_mask]))))
        sig_diff = diff / max(mad_bg, 1e-30)

        near = np.abs(ww - w0) <= 0.20
        peak_local_idx = int(np.flatnonzero(near)[np.argmax(diff[near])])
        peak_z_raw = float(sig_diff[peak_local_idx])
        peak_w = float(ww[peak_local_idx])
        peak_q = int(qw[peak_local_idx])
        bad_near = int((qw[near] != 0).sum())

        # Count other >= 6-sigma spikes in +-3.0 A (checks for FP comb or cosmic ray cluster / bad order!)
        # Exclude +-0.2 A around w0
        other_pos = sig_diff[bg_mask]
        n_other_6sig = int(np.sum(other_pos > 6.0))
        min_neg_near = float(np.min(sig_diff[near]))

        # Check raw ERR behavior at peak vs background (cosmic rays often spike ERR or have asymmetric width)
        err_ratio = np.nan
        if np.isfinite(ew[peak_local_idx]) and np.isfinite(np.nanmedian(ew[bg_mask])) and np.nanmedian(ew[bg_mask]) > 0:
            err_ratio = float(ew[peak_local_idx] / np.nanmedian(ew[bg_mask]))

        # Check symmetry and pixel span above half-maximum
        half_max = 0.5 * diff[peak_local_idx]
        above_hm = np.flatnonzero(near & (diff >= half_max))
        n_px_fwhm = len(above_hm)
        dv_px = C_KMS * (ww[1] - ww[0]) / ww[0]
        raw_fwhm_kms = n_px_fwhm * dv_px

        # Check if spike is flat-topped or sharp-peaked (kurtosis/shape proxy)
        v_near = (ww[near] - peak_w) / peak_w * C_KMS
        d_near = diff[near]

        # Classify likely cause
        verdict = "NEEDS_FOLLOWUP"
        if bad_near > 0 or peak_q != 0:
            verdict = "BAD_QUAL_PIXEL"
        elif n_other_6sig >= 4:
            verdict = "MULTI_SPIKE_ORDER_OR_FP"
        elif raw_fwhm_kms < 1.3:
            verdict = "NARROW_COSMIC_RAY"
        elif min_neg_near < -5.0:
            verdict = "RINGING_OR_SHIFT_ARTIFACT"

        print(
            f"[{coll}] {host:10s} {tgt['date_obs']} w={peak_w:8.3f}A Z_cand={z_tr:5.1f} Z_raw={peak_z_raw:5.1f} "
            f"FWHM_raw={raw_fwhm_kms:4.2f}km/s ({n_px_fwhm}px) badQ={bad_near} other>6s={n_other_6sig:2d} "
            f"minNeg={min_neg_near:5.1f} errR={err_ratio:4.2f} catg={tgt['raw_catg']:7s} -> {verdict}",
            flush=True,
        )

        audit_rows.append(
            {
                "collection": coll,
                "hostname": host,
                "dp_id": target_dp,
                "date_obs": tgt["date_obs"],
                "bjd": tgt["bjd"],
                "wave_bary_A": peak_w,
                "wave_topo_A": float(cand["wave_topo_A"]),
                "raw_catg": tgt["raw_catg"],
                "procsoft": tgt["procsoft"],
                "z_cand": z_tr,
                "z_raw_vs_comp": peak_z_raw,
                "raw_fwhm_kms": raw_fwhm_kms,
                "n_px_fwhm": n_px_fwhm,
                "bad_qual_near": bad_near,
                "n_other_6sig_3A": n_other_6sig,
                "min_neg_near": min_neg_near,
                "err_ratio": err_ratio,
                "verdict": verdict,
            }
        )

        # Plot left: zoomed +-12 km/s raw flux + comparison + difference
        ax0 = axes[idx_row, 0]
        zoom = np.abs((ww - peak_w) / peak_w * C_KMS) <= 12.0
        vz = (ww[zoom] - peak_w) / peak_w * C_KMS
        ax0.step(vz, fw[zoom], where="mid", color="#2650c2", lw=1.3, label="Target epoch")
        ax0.step(vz, ref_f[zoom], where="mid", color="#586172", lw=1.0, ls="--", label="Bracketing median")
        ax0.axvline(0.0, color="#a8382a", ls=":", lw=0.9)
        ax0.set_title(
            f"[{coll}] {host} ({tgt['date_obs']}) λ={peak_w:.3f} Å | Z={z_tr:.1f}σ (raw {peak_z_raw:.1f}σ) "
            f"FWHM={raw_fwhm_kms:.2f} km/s | {verdict}",
            fontsize=8.5,
        )
        ax0.set_xlabel("Velocity offset (km/s)", fontsize=8)
        ax0.set_ylabel("Raw flux", fontsize=8)
        if idx_row == 0:
            ax0.legend(fontsize=7.5)
        ax0.grid(alpha=0.25)

        # Plot right: wide +-3.0 A difference in sigma units (shows FP comb / neighboring glitches!)
        ax1 = axes[idx_row, 1]
        ax1.plot(ww - peak_w, sig_diff, color="#2650c2", lw=0.8)
        ax1.axhline(6.0, color="#a8382a", ls="--", lw=0.7)
        ax1.axhline(-6.0, color="#a8382a", ls="--", lw=0.7)
        ax1.set_title(
            f"Wide ±3 Å residual (other>6σ: {n_other_6sig}, badQ: {bad_near}, catg: {tgt['raw_catg']})",
            fontsize=8.5,
        )
        ax1.set_xlabel("Δλ (Å)", fontsize=8)
        ax1.set_ylabel("Residual (σ)", fontsize=8)
        ax1.set_ylim(min(-8.0, min_neg_near - 2), max(12.0, peak_z_raw * 1.15))
        ax1.grid(alpha=0.25)

    fig.suptitle(f"{title_prefix} — Forensic Raw-FITS Audit of Top Isolated Mode C Transients", fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(out_png, dpi=135, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(audit_rows)


def main() -> None:
    sdir = Path("outputs/survey")
    tc = pd.read_csv(sdir / "transient_candidates.csv")
    planets = pd.read_parquet(sdir / "exoplanets_100pc.parquet")

    tv = tc[tc["vet_pass"] == True].copy()
    tv["topo_bin"] = (tv["wave_topo_A"] * 2.0).round() / 2.0
    tv["bjd_int"] = tv["bjd"].round().astype(int)
    topo_n = tv.groupby(["collection", "topo_bin"])["hostname"].nunique().rename("topo_n_stars")
    night_n = tv.groupby(["collection", "bjd_int"]).size().rename("night_n_hits")
    tv = tv.merge(topo_n, on=["collection", "topo_bin"]).merge(night_n, on=["collection", "bjd_int"])

    lamps = [
        4047.7, 4358.33, 4359.56, 5460.75, 5462.27, 5577.34, 5578.89,
        5769.60, 5771.20, 5790.66, 5792.27, 5889.95, 5891.58, 5895.92,
        5897.56, 6300.30, 6302.05, 6363.78, 6365.54,
    ]
    is_lamp = tv["wave_topo_A"].apply(lambda w: any(abs(w - l) < 1.0 for l in lamps))

    clean = tv[
        (~is_lamp)
        & (tv["topo_n_stars"] == 1)
        & (tv["night_n_hits"] == 1)
        & (tv["wave_topo_A"] < 7200.0)
        & (tv["wave_topo_A"] > 3820.0)
        & (tv["fit_fwhm_kms"] >= 1.6)
        & (tv["fit_fwhm_kms"] <= 3.0)
        & (tv["fit_rchi2"] < 2.5)
        & (tv["nb_ratio"] >= 0.65)
        & (tv["nb_ratio"] <= 1.15)
    ].sort_values("z_transient", ascending=False)

    esp_top = clean[clean["collection"] == "ESPRESSO"].head(8)
    harps_top = clean[clean["collection"] == "HARPS"].head(6)

    print("=== Auditing Top 8 Isolated ESPRESSO Mode C Transients ===", flush=True)
    df_esp = inspect_shortlist(esp_top, planets, sdir / "mode_c_forensic_espresso.png", "ESPRESSO")
    print("\n=== Auditing Top 6 Isolated HARPS Mode C Transients ===", flush=True)
    df_harps = inspect_shortlist(harps_top, planets, sdir / "mode_c_forensic_harps.png", "HARPS")

    all_audit = pd.concat([df_esp, df_harps], ignore_index=True)
    all_audit.to_csv(sdir / "mode_c_forensic_audit.csv", index=False)
    print(f"\nSaved forensic audit table to {sdir / 'mode_c_forensic_audit.csv'}")


if __name__ == "__main__":
    main()
