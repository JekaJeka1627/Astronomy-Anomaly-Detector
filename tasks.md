
# Tasks

## Phase 1 — Foundations
- [ ] Set capture metadata template (time, lat/lon, camera, lens, exposure).
- [ ] Implement TLE fetch & cache (Celestrak) into `data/tle/`.
- [ ] Implement `ephemeris.match_tracks(...)` using skyfield.
- [ ] Add simple motion detector (OpenCV) with min‑area and persistence.
- [ ] Implement ADS‑B stub & interface (real feed optional).
- [ ] CLI: `run_pipeline.py` over folder of clips/frames.

## Phase 2 — Artifact & Physics Filters
- [ ] Heuristics for meteors (angular velocity + radiant windows).
- [ ] Scintillation / twinkle pattern check (temporal brightness variance).
- [ ] Lens artifacts (specular reflection geometry checks).
- [ ] Kinematics features: velocity, acceleration, jerk, turn rate.
- [ ] Physics flags: non‑ballistic maneuvers.

## Phase 3 — Unsupervised Model + Review
- [ ] Feature schema in `anomaly.py`.
- [ ] IsolationForest training from "normal" (known satellite/aircraft) clips.
- [ ] Threshold selection with PR curves on your data.
- [ ] Streamlit labeling UI for triage & incremental learning.

## Phase 4 — Packaging & Sharing
- [ ] JSON export schema for “anomaly reports”.
- [ ] (Optional) Privacy‑scrubbed share pack.
- [ ] Documentation site (mkdocs) with examples.
