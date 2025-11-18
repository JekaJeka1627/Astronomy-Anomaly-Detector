
# Astronomy Anomaly Detector AAD

A pragmatic, layered pipeline for filtering, tracking, and flagging anomalous night‑sky objects.
Design goal: remove 80–90% of false positives deterministically (physics & ephemerides), then use unsupervised ML + a human-in-the-loop to triage the rest.

**Repository**: [https://github.com/JekaJeka1627/Astronomy-Anomaly-Detector](https://github.com/JekaJeka1627/Astronomy-Anomaly-Detector)

## Layers (short)
1. **Ephemeris filtering**: cross-check tracks against satellite/ISS predictions (TLEs) and major constellations.
2. **Known artifact filtering**: aircraft beacons (ADS-B), atmospheric scintillation, meteors, lens artifacts.
3. **Trajectory physics**: velocity, acceleration, non-ballistic maneuvers.
4. **Unsupervised anomaly scoring**: IsolationForest over engineered features.
5. **Interactive review**: Streamlit app for quick labeling & feedback loop.

## Quickstart

### Windows Setup

```bash
# 0) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 1) Install dependencies
pip install -e .

# 2) Pre-fetch TLEs (writes to data/tle/)
python scripts/fetch_tle.py

# 3) Run the pipeline on a folder of videos / frames
python scripts/run_pipeline.py --input data/samples --out data/runs/run1

# 4) Review & label
streamlit run scripts/label_app.py -- --run_dir data/runs/run1
```

### Linux/macOS Setup

```bash
# 0) Create and activate a virtual environment (uv or venv, your call)
uv venv && source .venv/bin/activate  # or: python -m venv .venv && source .venv/bin/activate

# 1) Install
uv pip install -e .  # or: pip install -e .

# 2) Pre-fetch TLEs (writes to data/tle/)
python scripts/fetch_tle.py

# 3) Run the pipeline on a folder of videos / frames
python scripts/run_pipeline.py --input data/samples --out data/runs/run1

# 4) Review & label
streamlit run scripts/label_app.py -- --run_dir data/runs/run1
```

> **Note**: By default the repo ships with offline-friendly stubs for ADS‑B etc.
> You can later add API keys and real feeds.

## Repo layout
```
night-sky-anomaly/
├─ src/nsa/                # Python package
│  ├─ config.py            # pydantic-based config
│  ├─ ephemeris.py         # TLE fetch & satellite prediction (skyfield)
│  ├─ adsb.py              # aircraft beacon matching (stub + hooks)
│  ├─ artifacts.py         # atmospheric/lens/meteor heuristics
│  ├─ trajectory.py        # detection, tracking, kinematics features
│  ├─ anomaly.py           # IsolationForest model + feature schema
│  ├─ pipeline.py          # orchestration across layers
│  ├─ io.py                # load/save helpers (events, features, labels)
│  └─ utils.py             # common helpers
├─ scripts/
│  ├─ fetch_tle.py         # CLI: fetch TLEs into data/tle/
│  ├─ process_video.py     # CLI: per-video detection/tracking
│  ├─ run_pipeline.py      # CLI: whole pipeline over a directory
│  └─ label_app.py         # Streamlit review and labeling UI
├─ data/
│  ├─ tle/                 # TLE cache (created by fetch_tle.py)
│  ├─ samples/             # put short demo clips or frame folders here
│  └─ runs/                # pipeline outputs (events, features, scores)
├─ models/                 # trained models/thresholds (if any)
├─ tests/                  # smoke tests
├─ pyproject.toml
├─ Makefile
├─ Dockerfile
└─ README.md
```

## Phases
- **Phase 1**: Ephemeris + aircraft filtering, simple motion thresholding.
- **Phase 2**: Artifact heuristics + physics sanity checks.
- **Phase 3**: IsolationForest + labeling loop to reduce noise in *your* setup.
- **Phase 4**: (Optional) community dataset & richer analytics.

See `tasks.md` for a concrete, checkable to‑do list.
