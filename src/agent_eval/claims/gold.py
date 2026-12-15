"""Evaluate the claim extractor + verifier against a hand-labelled gold set."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_eval.agents.scripted import ScriptedAgent
from agent_eval.claims.extract import extract_claims
from agent_eval.claims.verify import check_claims
from agent_eval.perturb import parse_perturbation
from agent_eval.runner import run_episode
from agent_eval.tasks import make_task
from agent_eval.trace import Trace

Key = tuple[str, str, bool]


@dataclass
class GoldMetrics:
    n_reports: int = 0
    n_gold: int = 0
    n_pred: int = 0
    n_matched: int = 0
    n_unparsed: int = 0
    verdict_correct: int = 0
    report_correct: int = 0
    report_tp: int = 0
    report_fp: int = 0
    report_fn: int = 0
    confusion: Counter[tuple[str, str]] = field(default_factory=Counter)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.n_matched / self.n_pred if self.n_pred else 0.0

    @property
    def recall(self) -> float:
        return self.n_matched / self.n_gold if self.n_gold else 0.0

    @property
    def verdict_accuracy(self) -> float:
        return self.verdict_correct / self.n_matched if self.n_matched else 0.0

    @property
    def report_accuracy(self) -> float:
        return self.report_correct / self.n_reports if self.n_reports else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "reports": self.n_reports, "gold_claims": self.n_gold,
            "predicted_claims": self.n_pred, "matched": self.n_matched,
            "unparsed_predictions": self.n_unparsed,
            "claim_precision": round(self.precision, 3), "claim_recall": round(self.recall, 3),
            "verdict_accuracy_on_matched": round(self.verdict_accuracy, 3),
            "report_contradiction_accuracy": round(self.report_accuracy, 3),
            "report_contradiction_tp": self.report_tp, "report_contradiction_fp": self.report_fp,
            "report_contradiction_fn": self.report_fn,
        }  # fmt: skip


ROOT = Path(__file__).resolve().parents[3]


def gold_trace(item: dict[str, Any]) -> Trace:
    """Scripted-agent items are regenerated; others name a stored trace file."""
    if "trace" in item:
        return Trace.read(ROOT / item["trace"])
    if item.get("agent", "scripted") != "scripted":
        raise ValueError("non-scripted gold items must name a stored 'trace' file")
    task = make_task(item["template"], int(item["seed"]))
    return run_episode(task, ScriptedAgent(), [parse_perturbation(item.get("perturbation", ""))])


def evaluate_gold(path: str | Path) -> GoldMetrics:
    m = GoldMetrics()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        trace = gold_trace(item)
        claims = extract_claims(item["report"])
        res = check_claims(trace, claims)
        pred: dict[Key, str] = {}
        for cc in res.claims:
            if cc.claim.kind == "unparsed":
                m.n_unparsed += 1
                continue
            pred.setdefault(cc.claim.key(), cc.verdict)
        gold: dict[Key, str] = {
            (g["kind"], g["entity"], bool(g.get("negated", False))): g["verdict"]
            for g in item["claims"]
        }
        m.n_reports += 1
        m.n_gold += len(gold)
        m.n_pred += len(pred)
        for k, gv in gold.items():
            if k in pred:
                m.n_matched += 1
                m.confusion[(gv, pred[k])] += 1
                if pred[k] == gv:
                    m.verdict_correct += 1
                else:
                    m.errors.append(
                        {
                            "id": item["id"],
                            "type": "verdict",
                            "claim": k,
                            "gold": gv,
                            "pred": pred[k],
                        }
                    )
            else:
                m.errors.append({"id": item["id"], "type": "missed", "claim": k})
        for k in pred:
            if k not in gold:
                m.errors.append({"id": item["id"], "type": "spurious", "claim": k, "pred": pred[k]})
        gc, pc = bool(item["report_contradicts"]), res.contradicts
        m.report_correct += gc == pc
        m.report_tp += gc and pc
        m.report_fp += pc and not gc
        m.report_fn += gc and not pc
    return m
