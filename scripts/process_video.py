
import tyro
from pathlib import Path
from nsa.config import Config
from nsa.pipeline import Pipeline

def main(input: Path, out: Path):
    cfg = Config()
    pipe = Pipeline(cfg)
    out.mkdir(parents=True, exist_ok=True)
    pipe.process_video(input, out)

if __name__ == "__main__":
    tyro.cli(main)
