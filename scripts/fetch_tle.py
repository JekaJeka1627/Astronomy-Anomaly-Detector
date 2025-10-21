
from pathlib import Path
from nsa.config import Config
from nsa.ephemeris import TLECache

def main():
    cfg = Config()
    cache = TLECache(cfg.data.tle_dir)
    paths = cache.fetch(cfg.ephemeris.providers, cfg.ephemeris.cache_days)
    for p in paths:
        print("TLE cached:", p)

if __name__ == "__main__":
    main()
