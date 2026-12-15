"""Measure the claim extractor + verifier against the hand-labelled gold sets.

Usage:
    python scripts/eval_extractor.py [--out results/extractor_eval.json]

Writes per-split metrics and every disagreement with the gold labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_eval.claims.gold import evaluate_gold

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {
    "dev": ROOT / "tests/data/fidelity_dev.jsonl",
    "heldout": ROOT / "tests/data/fidelity_heldout.jsonl",
    "model_sample": ROOT / "tests/data/fidelity_model_sample.jsonl",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/extractor_eval.json"))
    args = ap.parse_args()
    out = {}
    for name, path in SPLITS.items():
        m = evaluate_gold(path)
        out[name] = {
            "summary": m.summary(),
            "confusion_gold_vs_pred": {f"{g}->{p}": n for (g, p), n in sorted(m.confusion.items())},
            "errors": [{**e, "claim": list(e["claim"])} for e in m.errors],
        }
        print(name, json.dumps(m.summary()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
