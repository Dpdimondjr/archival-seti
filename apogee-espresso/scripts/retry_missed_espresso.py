"""Retry the 12 high-SNR ESPRESSO hosts that hit the transient 11:00 UTC ESO TAP timeout."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overnight_survey import _load_done, _save_done, process_host


def main() -> None:
    sdir = Path("outputs/survey")
    cache_dir = Path("outputs/cache")
    done_path = sdir / "done.json"
    done = _load_done(done_path)
    q = pd.read_csv(sdir / "queue_espresso.csv")
    planets = pd.read_parquet(sdir / "exoplanets_100pc.parquet")

    missed = q[(~q["hostname"].apply(lambda h: f"ESPRESSO:{h}" in done)) & (q["median_snr"] >= 10.0)]
    print(f"Retrying {len(missed)} missed high-SNR ESPRESSO hosts...", flush=True)
    for _, hrow in missed.iterrows():
        host = str(hrow["hostname"])
        key = f"ESPRESSO:{host}"
        host_planets = planets[planets["hostname"] == host].copy()
        process_host(
            hostname=host,
            collection="ESPRESSO",
            host_planets=host_planets,
            survey_dir=sdir,
            cache_dir=cache_dir,
            run_injection=False,
        )
        done.add(key)
        _save_done(done_path, done)
    print("Retry pass complete!", flush=True)


if __name__ == "__main__":
    main()
