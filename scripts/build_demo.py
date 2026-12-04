"""Build an offline HTML demo from the exported random forest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from spamfilter.data import ROOT, load_clean


def sample_inputs(predictions, clean, features):
    clean = clean.set_index("raw_row_id")
    examples = []
    for label, preferred_row, target_score in [(0, 3835, .655), (1, 118, .960)]:
        candidates = predictions.loc[predictions.label == label].set_index("raw_row_id")
        row = preferred_row
        if row not in candidates.index:
            row = int((candidates["Random forest"] - target_score).abs().idxmin())
        examples.append({"row": row, "label": label, "features": clean.loc[row, features].tolist()})
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "demo/index.html")
    args = parser.parse_args()
    bundle = json.loads((args.results / "browser_models.json").read_text())
    predictions = pd.read_csv(args.results / "test_predictions.csv")
    clean, _ = load_clean()
    payload = {
        "features": bundle["features"],
        "trees": bundle["models"]["Random forest"]["trees"],
        "selectedCutoff": bundle["thresholds"]["Random forest"]["10"],
        "samples": sample_inputs(predictions, clean, bundle["features"]),
    }
    demo = ROOT / "demo"
    text = (demo / "template.html").read_text(encoding="utf-8")
    text = text.replace("__FOREST_CODE__", (demo / "forest.js").read_text(encoding="utf-8"))
    text = text.replace("__PAGE_CODE__", (demo / "ui.js").read_text(encoding="utf-8"))
    model_json = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    html = text.replace("__MODEL_JSON__", model_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
