"""Probe ESO ESPRESSO public archive and cross-match against nearby exoplanet hosts."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from lasertomo.eso import query_all_public_espresso_summary
from lasertomo.exoplanets import query_exoplanets


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Querying NASA Exoplanet Archive (d <= 100 pc)...")
    planets = query_exoplanets(max_dist_pc=100.0)
    print(f"  -> {len(planets)} planets across {planets['hostname'].nunique()} hosts")

    print("Querying ESO ObsCore for all public ESPRESSO 1D spectra...")
    esp = query_all_public_espresso_summary()
    print(f"  -> {len(esp)} public ESPRESSO spectra")
    if "dataproduct_subtype" in esp.columns:
        print("  -> dataproduct_subtype counts:")
        print(esp["dataproduct_subtype"].value_counts(dropna=False).to_string())

    # Save raw tables for fast reuse
    planets.to_parquet(out_dir / "exoplanets_100pc.parquet", index=False)
    esp.to_parquet(out_dir / "espresso_public.parquet", index=False)

    # Cross-match unique host stars to ESPRESSO spectra within 60 arcsec
    # (generous radius to account for high proper motion like Proxima / Barnard's Star!)
    hosts = (
        planets.sort_values("sy_dist")
        .groupby("hostname", as_index=False)
        .agg(
            ra=("ra", "first"),
            dec=("dec", "first"),
            sy_dist=("sy_dist", "first"),
            sy_vmag=("sy_vmag", "first"),
            st_teff=("st_teff", "first"),
            st_mass=("st_mass", "first"),
            n_planets=("pl_name", "count"),
            any_transiting=("tran_flag", "max"),
            min_period_d=("pl_orbper", "min"),
            max_kmax_kms=("k_max_kms", "max"),
            planets=("pl_name", lambda s: ", ".join(s)),
        )
    )

    c_hosts = SkyCoord(ra=hosts["ra"].to_numpy() * u.deg, dec=hosts["dec"].to_numpy() * u.deg)
    c_esp = SkyCoord(ra=esp["s_ra"].to_numpy() * u.deg, dec=esp["s_dec"].to_numpy() * u.deg)

    idx_host_nn, sep_nn, _ = c_esp.match_to_catalog_sky(c_hosts)
    mask = sep_nn < 90.0 * u.arcsec

    matched = esp.loc[mask].copy()
    matched["hostname"] = hosts["hostname"].to_numpy()[idx_host_nn[mask]]
    matched["sep_arcsec"] = sep_nn[mask].arcsec

    # Keep science 1D spectra (check subtypes)
    summary = (
        matched.groupby("hostname", as_index=False)
        .agg(
            n_spectra=("dp_id", "count"),
            median_snr=("snr", "median"),
            max_snr=("snr", "max"),
            median_res=("em_res_power", "median"),
            total_exptime_h=("t_exptime", lambda s: s.sum() / 3600.0),
            baseline_days=("t_min", lambda s: s.max() - s.min()),
            max_sep_arcsec=("sep_arcsec", "max"),
        )
        .merge(hosts, on="hostname", how="left")
        .sort_values(["n_spectra", "sy_dist"], ascending=[False, True])
    )

    summary.to_csv(out_dir / "espresso_exoplanet_hosts.csv", index=False)
    print(f"\nMatched {len(summary)} exoplanet hosts ({len(matched)} total ESPRESSO spectra) within 100 pc!")
    cols = [
        "hostname",
        "sy_dist",
        "sy_vmag",
        "n_spectra",
        "median_snr",
        "baseline_days",
        "any_transiting",
        "n_planets",
        "max_kmax_kms",
    ]
    print("\nTop 35 exoplanet hosts by public ESPRESSO epoch count:")
    print(summary[cols].head(35).to_string(index=False))

    print("\nClosest 20 exoplanet hosts with >= 10 public ESPRESSO spectra:")
    closest = summary[summary["n_spectra"] >= 10].sort_values("sy_dist").head(20)
    print(closest[cols].to_string(index=False))


if __name__ == "__main__":
    main()
