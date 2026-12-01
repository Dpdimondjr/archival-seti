"""Stream-ingest public ESO ESPRESSO spectra for a target into a compact local cube."""

from __future__ import annotations

import argparse
from pathlib import Path

from lasertomo.ingest import ingest_target


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ESPRESSO spectra cube for an exoplanet host.")
    parser.add_argument("hostname", type=str)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius", type=float, default=120.0)
    parser.add_argument("--min-snr", type=float, default=10.0)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ingest_target(
        hostname=args.hostname,
        ra_deg=args.ra,
        dec_deg=args.dec,
        out_dir=args.out_dir,
        radius_arcsec=args.radius,
        max_epochs=args.max_epochs,
        min_snr=args.min_snr,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
