"""Decisive 2D raw CCD twin-slicer (SLICE A1 vs SLICE A2) test for ESPRESSO Mode C transients.

In ESPRESSO, starlight from Fiber A is split by an image slicer into TWO identical parallel
traces (SLICE A1 and SLICE A2, separated by ~10-20 pixels cross-dispersion) on the 2D CCD,
next to Fiber B (simultaneous Fabry-Perot).

- A real optical photon burst entering the 8.2m VLT MUST appear on BOTH SLICE A1 and SLICE A2
  at the exact same dispersion column (same wavelength) with matching flux!
- A CCD cosmic ray hits ONE localized streak/spot on ONE trace (absent on the twin slice)!
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import requests

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lasertomo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

from lasertomo.eso import ESO_DATA_PORTAL, query_spectra_near


def _get_prov1(dp_id: str) -> tuple[str, str, float]:
    r = requests.get(f"{ESO_DATA_PORTAL}/{dp_id}", timeout=90)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hdul:
        h0 = hdul[0].header
        prov1 = str(h0.get("PROV1", "")).replace(".fits", "")
        mode = str(h0.get("ESO INS MODE", "")) + "_" + str(h0.get("ESO DET BINX", "")) + "x" + str(h0.get("ESO DET BINY", ""))
        bjd = float(h0.get("ESO QC BJD", float(h0.get("MJD-OBS", np.nan)) + 2400000.5))
    return prov1, mode, bjd


def _download_red_ccd(raw_id: str) -> tuple[np.ndarray, dict]:
    """Download raw 2D ESPRESSO frame (.fits.Z) into memory and return RED-arm CCD image (HDU 2)."""
    url = f"{ESO_DATA_PORTAL}/{raw_id}"
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    raw_bytes = r.content
    if raw_bytes[:2] in (b"\x1f\x9d", b"\x1f\x8b"):
        raw_bytes = subprocess.check_output(["gunzip", "-c"], input=raw_bytes)
    with fits.open(io.BytesIO(raw_bytes)) as hdul:
        info = [(i, h.name, getattr(h, "shape", None)) for i, h in enumerate(hdul)]
        # ESPRESSO raw FITS: HDU 1 = CHIP1 (BLUE), HDU 2 = CHIP2 (RED)
        red_idx = 2 if len(hdul) > 2 and hdul[2].data is not None else 1
        img = np.asarray(hdul[red_idx].data, dtype=np.float32)
        h0 = dict(
            raw_id=raw_id,
            hdus=info,
            red_hdu=red_idx,
            exptime=float(hdul[0].header.get("EXPTIME", np.nan)),
            date_obs=str(hdul[0].header.get("DATE-OBS", ""))[:19],
        )
    return img, h0


def check_target(host: str, dp_target: str, w_cand_A: float, planets: pd.DataFrame, out_dir: Path) -> None:
    print(f"\n=== 2D Twin-Slicer CCD Check: {host} (λ={w_cand_A:.3f} Å, S1D={dp_target}) ===", flush=True)
    prov_tgt, mode_tgt, bjd_tgt = _get_prov1(dp_target)
    print(f"  Target raw 2D: {prov_tgt} (mode={mode_tgt}, BJD={bjd_tgt:.3f})", flush=True)

    # Find nearest comparison epoch with identical binning/mode
    prow = planets[planets["hostname"] == host].iloc[0]
    df = query_spectra_near(float(prow["ra"]), float(prow["dec"]), collection="ESPRESSO", radius_arcsec=120.0)
    df["dt"] = np.abs((df["t_min"] + 2400000.5) - bjd_tgt)
    others = df[df["dt"] > 0.2].sort_values("dt").head(8)

    prov_comp = None
    for dp_c in others["dp_id"]:
        pc, mc, _ = _get_prov1(str(dp_c))
        if mc == mode_tgt:
            prov_comp = pc
            print(f"  Matched comparison raw 2D: {prov_comp} (mode={mc})", flush=True)
            break
    if prov_comp is None:
        print("  [skip] Could not find matching-mode comparison raw frame.", flush=True)
        return

    img_t, meta_t = _download_red_ccd(prov_tgt)
    print(f"  Loaded target RED CCD {img_t.shape} (HDUs={meta_t['hdus']})", flush=True)
    img_c, meta_c = _download_red_ccd(prov_comp)
    print(f"  Loaded comp   RED CCD {img_c.shape}", flush=True)

    if img_t.shape != img_c.shape:
        print(f"  [skip] Shape mismatch: {img_t.shape} vs {img_c.shape}")
        return

    # Bias-subtract using median of each frame and scale comparison to match target stellar flux
    med_t = float(np.median(img_t))
    med_c = float(np.median(img_c))
    t0 = img_t - med_t
    c0 = img_c - med_c
    # Scale using 95th percentile (bright stellar traces, unaffected by sparse cosmic rays)
    q_t = float(np.percentile(t0, 95))
    q_c = float(np.percentile(c0, 95))
    scale = (q_t / q_c) if q_c > 0 else 1.0
    diff = t0 - scale * c0

    # Find all cosmic rays / excess spots on RED CCD where target exceeds comparison by > 15x local MAD
    # Focus on pixels sitting ON illuminated stellar traces (c0 > 0.3 * q_c)
    on_trace = c0 > (0.25 * q_c)
    # Local noise estimate from negative side of diff on traces
    neg = diff[on_trace & (diff < 0)]
    sig_est = float(1.4826 * np.median(np.abs(neg))) if len(neg) > 100 else 10.0

    # Find top isolated excess clusters on illuminated traces (excluding Fabry-Perot Fiber B if possible,
    # and checking twin-slice symmetry +-10..35 px perpendicular to trace!).
    # First check orientation: which axis is dispersion vs cross-dispersion?
    # Along dispersion, traces vary slowly; across dispersion, traces oscillate rapidly every ~15-50 px.
    grad_y = float(np.mean(np.abs(np.diff(c0, axis=0))))
    grad_x = float(np.mean(np.abs(np.diff(c0, axis=1))))
    # Cross-dispersion has much larger pixel-to-pixel gradient!
    xdisp_axis = 0 if grad_y > grad_x else 1
    print(f"  RED CCD grad_y={grad_y:.1f}, grad_x={grad_x:.1f} -> cross-dispersion axis={xdisp_axis}, scale={scale:.3f}, sig={sig_est:.1f} ADU", flush=True)

    # Locate top 6 sharpest excess peaks on illuminated traces!
    z_map = np.where(on_trace, diff / sig_est, 0.0)
    flat_idx = np.argsort(z_map.ravel())[::-1]
    peaks = []
    ny, nx = diff.shape
    for fi in flat_idx:
        if z_map.ravel()[fi] < 15.0:
            break
        py, px = divmod(int(fi), nx)
        if all((abs(py - qy) > 40 or abs(px - qx) > 40) for qy, qx, _ in peaks):
            peaks.append((py, px, float(z_map[py, px])))
            if len(peaks) >= 6:
                break

    print(f"  Found {len(peaks)} >15σ on-trace excess spots on RED CCD:", flush=True)
    # Render 2D cutouts of all top on-trace excess spots (target, comp, diff) to visually inspect twin slices!
    if peaks:
        fig, axes = plt.subplots(len(peaks), 3, figsize=(13, 3.0 * len(peaks)), squeeze=False)
        for i, (py, px, zv) in enumerate(peaks):
            # Window: +-35 px cross-dispersion (captures BOTH SLICE A1, SLICE A2, and Fiber B!), +-25 px dispersion
            hy, hx = (40, 25) if xdisp_axis == 0 else (25, 40)
            y0, y1 = max(0, py - hy), min(ny, py + hy + 1)
            x0, x1 = max(0, px - hx), min(nx, px + hx + 1)
            cut_t = t0[y0:y1, x0:x1]
            cut_c = (scale * c0)[y0:y1, x0:x1]
            cut_d = diff[y0:y1, x0:x1]

            # Measure twin-slice correlation: collapse diff along dispersion (+-4 px around peak) -> 1D cross-dispersion profile!
            if xdisp_axis == 0:
                prof_c = np.mean(cut_c[:, max(0, px - x0 - 4) : px - x0 + 5], axis=1)
                prof_d = np.mean(cut_d[:, max(0, px - x0 - 4) : px - x0 + 5], axis=1)
            else:
                prof_c = np.mean(cut_c[max(0, py - y0 - 4) : py - y0 + 5, :], axis=0)
                prof_d = np.mean(cut_d[max(0, py - y0 - 4) : py - y0 + 5, :], axis=0)

            # Check if a SECOND distinct positive peak exists in prof_d within 8..30 px of center (twin slice!)
            mid = len(prof_d) // 2
            c_peak = float(prof_d[mid])
            ring = np.concatenate([prof_d[max(0, mid - 30) : max(0, mid - 7)], prof_d[min(len(prof_d), mid + 8) : min(len(prof_d), mid + 31)]])
            twin_ratio = float(np.max(ring) / max(c_peak, 1e-6)) if len(ring) else 0.0
            verdict = "TWIN_SLICE_PHOTONS!" if twin_ratio > 0.35 else "SINGLE_TRACE_COSMIC_RAY"
            print(f"    Spot #{i+1}: (y={py}, x={px}) Z={zv:6.1f}σ | twin_slice_ratio={twin_ratio:5.2f} -> {verdict}", flush=True)

            vmin_c, vmax_c = np.percentile(cut_c, [5, 99])
            axes[i, 0].imshow(cut_t, origin="lower", aspect="auto", vmin=vmin_c, vmax=vmax_c, cmap="viridis")
            axes[i, 0].set_title(f"Target RED CCD ({py},{px})", fontsize=8.5)
            axes[i, 1].imshow(cut_c, origin="lower", aspect="auto", vmin=vmin_c, vmax=vmax_c, cmap="viridis")
            axes[i, 1].set_title("Comparison epoch (shows twin slices A1/A2)", fontsize=8.5)
            im = axes[i, 2].imshow(cut_d, origin="lower", aspect="auto", vmin=-5 * sig_est, vmax=min(40 * sig_est, float(cut_d.max())), cmap="RdBu_r")
            axes[i, 2].set_title(f"DIFF: Z={zv:.1f}σ | twin={twin_ratio:.2f} -> {verdict}", fontsize=8.5)
            fig.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)

        fig.suptitle(f"{host} ({meta_t['date_obs']}) — Raw 2D RED CCD Twin-Slicer Difference Test ({prov_tgt})", fontsize=10.5, y=1.0)
        fig.tight_layout()
        slug = host.lower().replace(" ", "_")
        out_png = out_dir / f"ccd_2d_slicer_{slug}.png"
        fig.savefig(out_png, dpi=135, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved 2D CCD diagnostic figure: {out_png}", flush=True)


def main() -> None:
    sdir = Path("outputs/survey")
    out_dir = sdir / "ephemeris_closure"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(sdir / "mode_c_forensic_audit.csv")
    planets = pd.read_parquet(sdir / "exoplanets_100pc.parquet")

    # Test our top 2 boxy ESPRESSO Mode C candidates: TOI-512 (6964.49 A) & HD 210277 (6861.97 A)
    for host in ["TOI-512", "HD 210277"]:
        sub = audit[(audit["collection"] == "ESPRESSO") & (audit["hostname"] == host)]
        if len(sub) > 0:
            row = sub.iloc[0]
            check_target(host, str(row["dp_id"]), float(row["wave_bary_A"]), planets, out_dir)


if __name__ == "__main__":
    main()
