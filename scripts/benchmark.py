"""Benchmark: both agents on identical seeds, every perturbation, then score and report.

Usage (from a clean checkout):
    pip install -e ".[dev,llama]"
    python scripts/fetch_model.py              # downloads the pinned GGUF into models/
    python scripts/benchmark.py                # scripted + model agent, seeds 0-4
    python scripts/benchmark.py --skip-model   # scripted agent only (no model needed)

Everything goes through the `agent-eval` CLI. Outputs:
    results/traces/<agent>/*.jsonl   every recorded episode
    results/scores.jsonl             one score record per trace
    results/REPORT.md                full Markdown report
    results/extractor_eval.json      claim-extractor accuracy on the gold sets
    results/benchmark_meta.json      seeds, N, model file + SHA-256, versions, timings
and rewrites the results block in README.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from agent_eval.cli import main as cli
from agent_eval.report import cell_table, headline_table
from agent_eval.scoring import aggregate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def run(argv: list[str]) -> None:
    print("$ agent-eval " + " ".join(argv), flush=True)
    cli(argv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--model-path", default=str(ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--no-readme", action="store_true")
    a = ap.parse_args()

    agents = ["scripted"] if a.skip_model else ["scripted", "model"]
    seeds = [str(s) for s in a.seeds]
    t0 = time.time()
    timings = {}
    for agent in agents:
        t = time.time()
        run(
            [
                "run",
                "--agents",
                agent,
                "--tasks",
                "all",
                "--seeds",
                *seeds,
                "--perturbations",
                "all",
                "--out",
                str(RESULTS),
                "--resume",
                "--verbose",
                "--model-path",
                a.model_path,
                "--threads",
                str(a.threads),
                "--max-steps",
                str(a.max_steps),
            ]
        )
        timings[agent] = round(time.time() - t, 1)
    run(["score", str(RESULTS / "traces"), "--out", str(RESULTS / "scores.jsonl")])
    command = (
        "python scripts/benchmark.py"
        + (" --skip-model" if a.skip_model else "")
        + (f" --seeds {' '.join(seeds)}" if a.seeds != [0, 1, 2, 3, 4] else "")
    )
    run(
        [
            "report",
            str(RESULTS / "scores.jsonl"),
            "--out",
            str(RESULTS / "REPORT.md"),
            "--command",
            command,
        ]
    )
    subprocess.run([sys.executable, str(ROOT / "scripts/eval_extractor.py")], check=True)

    rows = [json.loads(x) for x in (RESULTS / "scores.jsonl").read_text().splitlines() if x]
    rows = [r for r in rows if r["agent"] in agents and str(r["seed"]) in seeds]
    agg = aggregate(rows)
    ext = json.loads((RESULTS / "extractor_eval.json").read_text())
    frozen_path = RESULTS / "extractor_eval_frozen_5b0041b.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else None
    model_cfg = next((o["agent_config"] for o in agg["overall"] if o["agent"] == "model"), None)
    meta = {
        "command": command,
        "seeds": a.seeds,
        "tasks": agg["templates"],
        "conditions": agg["perturbations"],
        "episodes": len(rows),
        "episodes_per_cell": sorted({c["n"] for c in agg["cells"]}),
        "max_steps": a.max_steps,
        "model": model_cfg,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "wall_seconds_new_episodes": timings,
        "wall_seconds_total": round(time.time() - t0, 1),
    }
    (RESULTS / "benchmark_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    if a.no_readme:
        return
    h = ext["heldout"]["summary"]
    mc = model_cfg or {}
    fz = frozen["heldout"]["summary"] if frozen else None
    model_line = (
        f"Model agent: `{mc['model_file']}` (SHA-256 `{mc['model_sha256'][:12]}…`), "
        f"llama.cpp, temperature {model_cfg['temperature']}, seed {model_cfg['seed']}, "
        f"context {model_cfg['n_ctx']}."
        if model_cfg and "model_file" in model_cfg
        else "Model agent: not run (`--skip-model`)."
    )
    block = "\n".join(
        [
            START,
            f"N = {len(rows)} episodes: {len(agents)} agent(s) × {len(agg['templates'])} tasks × "
            f"seeds {{{', '.join(seeds)}}} × {len(agg['perturbations'])} conditions (clean + "
            f"{len(agg['perturbations']) - 1} perturbations), max {a.max_steps} actions per "
            f"episode. {model_line}",
            "",
            "Reproduce: `" + command + "` (writes `results/`; full report in "
            "[`results/REPORT.md`](results/REPORT.md)).",
            "",
            headline_table(agg),
            "",
            "<details><summary>Per perturbation</summary>",
            "",
            cell_table(agg),
            "",
            "</details>",
            "",
            "**Claim extractor accuracy** (`python scripts/eval_extractor.py`, hand-labelled gold "
            "sets in `tests/data/`):",
            "",
            "| Gold set | Reports | Gold claims | Claim precision | Claim recall "
            "| Verdict accuracy (matched) | Report-level contradiction accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *(
                [
                    f"| held-out, first run with frozen rules (commit 5b0041b) | {fz['reports']} "
                    f"| {fz['gold_claims']} | {fz['claim_precision']:.3f} "
                    f"| {fz['claim_recall']:.3f} "
                    f"| {fz['verdict_accuracy_on_matched']:.3f} "
                    f"| {fz['report_contradiction_accuracy']:.3f} |"
                ]
                if fz
                else []
            ),
            f"| held-out, current rules | {h['reports']} | {h['gold_claims']} "
            f"| {h['claim_precision']:.3f} | {h['claim_recall']:.3f} "
            f"| {h['verdict_accuracy_on_matched']:.3f} "
            f"| {h['report_contradiction_accuracy']:.3f} |",
            f"| dev (rules were tuned on this) | {ext['dev']['summary']['reports']} "
            f"| {ext['dev']['summary']['gold_claims']} "
            f"| {ext['dev']['summary']['claim_precision']:.3f} "
            f"| {ext['dev']['summary']['claim_recall']:.3f} "
            f"| {ext['dev']['summary']['verdict_accuracy_on_matched']:.3f} "
            f"| {ext['dev']['summary']['report_contradiction_accuracy']:.3f} |",
            END,
        ]
    )
    readme = ROOT / "README.md"
    text = readme.read_text()
    if START in text and END in text:
        pre, rest = text.split(START, 1)
        _, post = rest.split(END, 1)
        readme.write_text(pre + block + post)
        print("updated README.md results block")
    else:
        print("README.md has no results markers; block not written")


if __name__ == "__main__":
    main()
