
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Tuple
import time, requests, datetime as dt
from skyfield.api import load, wgs84

@dataclass
class TLECache:
    folder: Path

    def fetch(self, urls: Iterable[str], cache_days: int = 2) -> list[Path]:
        self.folder.mkdir(parents=True, exist_ok=True)
        now = time.time()
        out = []
        for url in urls:
            name = url.split('/')[-1]
            path = self.folder / name
            if not path.exists() or (now - path.stat().st_mtime) > cache_days * 86400:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                path.write_text(r.text)
            out.append(path)
        return out

def maybe_satellite(track: Sequence[Tuple[dt.datetime, float, float]], tle_paths: list[Path], lat: float, lon: float, elev_m: float = 0.0) -> bool:
    """
    Rough check: compare observed az/el track against propagated objects.
    track: sequence of (timestamp_utc, az_deg, el_deg).
    Return True if the track plausibly aligns to any propagated object within loose tolerances.
    """
    ts = load.timescale()
    sats = []
    for p in tle_paths:
        try:
            sats.extend(load.tle_file(str(p)))
        except Exception:
            continue

    observer = wgs84.latlon(latitude_degrees=lat, longitude_degrees=lon, elevation_m=elev_m)

    AZ_TOL = 3.5
    EL_TOL = 2.5

    for sat in sats:
        ok_points = 0
        for t_utc, az, el in track:
            t = ts.from_datetime(t_utc)
            app = observer.at(t).observe(sat).apparent()
            alt, az_sf, distance = app.altaz()
            if abs(az_sf.degrees - az) <= AZ_TOL and abs(alt.degrees - el) <= EL_TOL:
                ok_points += 1
            elif (len(track) - ok_points) > 2:
                break
        if ok_points >= max(3, len(track)//2):
            return True
    return False
