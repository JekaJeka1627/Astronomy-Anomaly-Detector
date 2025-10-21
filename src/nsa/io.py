
from __future__ import annotations
from pathlib import Path
import json

def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))

def read_json(path: Path):
    return json.loads(Path(path).read_text())

def save_features(run_dir: Path, video_name: str, feats: list[dict]) -> None:
    write_json(run_dir / f"{video_name}.features.json", feats)

def save_scores(run_dir: Path, video_name: str, scores) -> None:
    write_json(run_dir / f"{video_name}.scores.json", {"scores": list(map(float, scores))})
