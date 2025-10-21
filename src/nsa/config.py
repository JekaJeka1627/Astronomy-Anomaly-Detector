
from __future__ import annotations
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional

class DataPaths(BaseModel):
    root: Path = Path("data")
    tle_dir: Path = Path("data/tle")
    runs_dir: Path = Path("data/runs")
    samples_dir: Path = Path("data/samples")

class EphemerisCfg(BaseModel):
    providers: list[str] = Field(default_factory=lambda: [
        "https://celestrak.org/NORAD/elements/gp/starlink.txt",
        "https://celestrak.org/NORAD/elements/gp/active.txt",
        "https://celestrak.org/NORAD/elements/gp/visual.txt",
    ])
    cache_days: int = 2

class ADSBCfg(BaseModel):
    enabled: bool = False
    endpoint: Optional[str] = None
    api_key: Optional[str] = None

class Thresholds(BaseModel):
    min_track_frames: int = 5
    min_object_area: int = 9
    max_star_twinkle_var: float = 0.02

class Config(BaseModel):
    data: DataPaths = DataPaths()
    ephemeris: EphemerisCfg = EphemerisCfg()
    adsb: ADSBCfg = ADSBCfg()
    thresholds: Thresholds = Thresholds()
