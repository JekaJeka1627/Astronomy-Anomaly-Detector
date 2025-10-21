
from __future__ import annotations
from pathlib import Path

def list_videos(folder: Path) -> list[Path]:
    videos = []
    for ext in ("*.mp4","*.mov","*.avi","*.mkv"):
        videos.extend(Path(folder).glob(ext))
    return sorted(videos)
