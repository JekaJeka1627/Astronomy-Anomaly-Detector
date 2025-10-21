
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import cv2, json
from .config import Config
from .ephemeris import TLECache
from .trajectory import simple_motion_tracks, kinematics_features
from .anomaly import IFModel
from . import io as iohelpers
from .utils import list_videos

@dataclass
class Pipeline:
    cfg: Config

    def prepare_ephemeris(self) -> list[Path]:
        cache = TLECache(self.cfg.data.tle_dir)
        return cache.fetch(self.cfg.ephemeris.providers, self.cfg.ephemeris.cache_days)

    def process_video(self, video_path: Path, out_dir: Path, fps_override: Optional[float]=None) -> None:
        cap = cv2.VideoCapture(str(video_path))
        fps = fps_override or (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = []
        ok, frame = cap.read()
        max_frames = 600
        while ok and len(frames) < max_frames:
            frames.append(frame)
            ok, frame = cap.read()
        cap.release()

        tracks = simple_motion_tracks(frames, min_area=self.cfg.thresholds.min_object_area)
        feats = [kinematics_features(t, fps=fps) for t in tracks]
        iohelpers.save_features(out_dir, video_path.stem, feats)

    def score_run(self, run_dir: Path) -> None:
        # aggregate all features
        all_feats = []
        for f in Path(run_dir).glob("*.features.json"):
            feats = json.loads(Path(f).read_text())
            if isinstance(feats, list):
                all_feats.extend(feats)
        if not all_feats:
            return
        model = IFModel.train_from_normal(all_feats)
        for f in Path(run_dir).glob("*.features.json"):
            feats = json.loads(Path(f).read_text())
            scores = model.score(feats) if feats else []
            iohelpers.save_scores(run_dir, Path(f).stem.replace(".features",""), scores.tolist())
