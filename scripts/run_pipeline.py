
import tyro
from pathlib import Path
from nsa.config import Config
from nsa.pipeline import Pipeline
from nsa.utils import list_videos

def main(input: Path, out: Path):
    cfg = Config()
    pipe = Pipeline(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tle = pipe.prepare_ephemeris()
    print(f"Fetched {len(tle)} TLE files")
    vids = list_videos(input)
    for v in vids:
        print("Processing", v)
        pipe.process_video(v, out)
    pipe.score_run(out)
    print("Done. See:", out)

if __name__ == "__main__":
    tyro.cli(main)
