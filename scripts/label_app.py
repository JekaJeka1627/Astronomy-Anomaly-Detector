
import argparse
from pathlib import Path
import json
import streamlit as st

def load_scores(run_dir: Path):
    items = []
    for s in sorted(run_dir.glob("*.scores.json")):
        data = json.loads(s.read_text())
        items.append((s.stem, data.get("scores", [])))
    return items

def main(run_dir: Path):
    st.title("Night Sky Anomaly — Review & Label")
    st.write("Triage candidates; export labels for incremental learning.")
    items = load_scores(run_dir)
    if not items:
        st.info("No scored items found. Run the pipeline first.")
        return
    labels = {}
    for name, scores in items:
        score = max(scores) if scores else 0.0
        st.subheader(name)
        st.write(f"Max anomaly score: **{score:.3f}**")
        choice = st.radio("Label", ["unknown","satellite","aircraft","artifact","interesting"], horizontal=True, key=name)
        labels[name] = choice
        st.divider()
    if st.button("Export labels.json"):
        out = run_dir / "labels.json"
        out.write_text(json.dumps(labels, indent=2))
        st.success(f"Wrote {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.run_dir)
