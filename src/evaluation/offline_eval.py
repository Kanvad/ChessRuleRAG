"""Offline benchmark runner: Ablation study + Refusal Gate calibration + optional E2E LLM eval."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.evaluation.metrics import compute_refusal_metrics, hit_at_k, mrr_at_k, recall_at_k
from src.pipeline import ChessRAGPipeline


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    """Read JSONL golden evaluation test cases."""
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def calibrate_rerank_threshold(
    answerable_max_scores: list[float],
    unanswerable_max_scores: list[float],
) -> tuple[float, float]:
    """Sweep candidate thresholds to maximize Refusal F1 with minimal false refusals."""
    candidates = [round(-5.0 + 0.25 * i, 2) for i in range(41)]  # -5.00 to +5.00
    best_threshold = -1.5
    best_objective = -1.0

    y_true = [False] * len(answerable_max_scores) + [True] * len(unanswerable_max_scores)
    scores = answerable_max_scores + unanswerable_max_scores

    for tau in candidates:
        y_pred = [s < tau for s in scores]
        m = compute_refusal_metrics(y_true, y_pred)
        # Prefer high F1 while penalizing false refusals on valid chess rules
        objective = m.f1 - 0.5 * m.false_refusal_rate
        if objective > best_objective:
            best_objective = objective
            best_threshold = tau

    return best_threshold, round(best_objective, 4)


def run_ablation_benchmark(
    settings: Settings | None = None,
    use_llm_translation: bool = False,
    run_e2e_generation: bool = False,
    max_e2e_samples: int = 0,
) -> dict[str, Any]:
    """Run offline evaluation across 4 ablation configurations on Golden Dataset."""
    cfg = settings or get_settings()
    dataset = load_golden_dataset(cfg.golden_dataset_file)
    pipeline = ChessRAGPipeline(cfg)
    # Warm up local CPU models once so per-query latency reflects steady-state performance
    pipeline.retrieve_only("castling king", translation_mode="none", use_bm25=True, use_reranker=True)

    translation_mode = "llm" if (use_llm_translation and pipeline.llm_client.is_configured) else "glossary"

    configs = [
        {
            "name": "1. Baseline (Vector thuần, không dịch)",
            "translation_mode": "none",
            "use_bm25": False,
            "use_reranker": False,
        },
        {
            "name": "2. + Dịch & Chuẩn hóa FIDE",
            "translation_mode": translation_mode,
            "use_bm25": False,
            "use_reranker": False,
        },
        {
            "name": "3. + Hybrid Search (BM25 + RRF)",
            "translation_mode": translation_mode,
            "use_bm25": True,
            "use_reranker": False,
        },
        {
            "name": "4. Full Pipeline (+ Reranker & Gate)",
            "translation_mode": translation_mode,
            "use_bm25": True,
            "use_reranker": True,
        },
    ]

    ablation_summary: list[dict[str, Any]] = []
    detailed_cases: list[dict[str, Any]] = []
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []

    for spec in configs:
        hits: list[float] = []
        mrrs: list[float] = []
        recalls: list[float] = []
        latencies: list[float] = []
        y_true_refuse: list[bool] = []
        y_pred_refuse: list[bool] = []

        is_full = spec["use_reranker"]

        for item in dataset:
            trace = pipeline.retrieve_only(
                question=item["question"],
                translation_mode=spec["translation_mode"],
                use_bm25=spec["use_bm25"],
                use_reranker=spec["use_reranker"],
                threshold=cfg.rerank_threshold,
            )
            retrieved_ids = [c.chunk.article_id for c in trace.retrieved_chunks]
            max_rerank = max(
                (c.rerank_score for c in trace.retrieved_chunks if c.rerank_score is not None),
                default=-10.0,
            )

            should_refuse = bool(item["should_refuse"])
            pred_refuse = len(trace.selected_chunks) == 0 if is_full else False

            y_true_refuse.append(should_refuse)
            y_pred_refuse.append(pred_refuse)
            latencies.append(trace.latency.total_ms)

            if not should_refuse:
                h = hit_at_k(retrieved_ids, item["expected_articles"], k=cfg.final_top_k)
                m = mrr_at_k(retrieved_ids, item["expected_articles"], k=cfg.final_top_k)
                r = recall_at_k(retrieved_ids, item["expected_articles"], k=cfg.final_top_k)
                hits.append(h)
                mrrs.append(m)
                recalls.append(r)
                if is_full:
                    answerable_scores.append(max_rerank)
            else:
                if is_full:
                    unanswerable_scores.append(max_rerank)

            if is_full:
                if should_refuse:
                    passed = pred_refuse
                    status = "PASS (Từ chối Tầng 1)" if pred_refuse else "CHECK (Chuyển Tầng 2 LLM)"
                else:
                    passed = (not pred_refuse) and (
                        hit_at_k(retrieved_ids, item["expected_articles"], k=cfg.final_top_k) > 0
                    )
                    status = "PASS" if passed else ("FAIL (Từ chối nhầm)" if pred_refuse else "FAIL (Miss)")

                detailed_cases.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "question": item["question"],
                        "translated_query": trace.translated_query,
                        "expected_articles": ", ".join(item["expected_articles"]) or "(Từ chối)",
                        "top3_retrieved": ", ".join(retrieved_ids[:3]),
                        "max_rerank_score": round(max_rerank, 3),
                        "should_refuse": should_refuse,
                        "gate_refused": pred_refuse,
                        "status": status,
                        "passed": passed,
                    }
                )

        refusal = compute_refusal_metrics(y_true_refuse, y_pred_refuse)
        ablation_summary.append(
            {
                "config": spec["name"],
                "hit_rate_at_5": round(sum(hits) / len(hits), 4) if hits else 0.0,
                "mrr_at_5": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
                "recall_at_5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
                "refusal_precision": refusal.precision,
                "refusal_recall": refusal.recall,
                "refusal_f1": refusal.f1,
                "false_refusal_rate": refusal.false_refusal_rate,
                "avg_retrieval_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            }
        )

    recommended_tau, best_obj = calibrate_rerank_threshold(
        answerable_scores, unanswerable_scores
    )

    # Optional end-to-end OpenRouter generation check on a subset or full dataset
    e2e_summary: dict[str, Any] | None = None
    if run_e2e_generation and pipeline.llm_client.is_configured:
        subset = dataset[:max_e2e_samples] if max_e2e_samples > 0 else dataset
        e2e_true: list[bool] = []
        e2e_pred: list[bool] = []
        citation_ok_count = 0
        answerable_e2e_count = 0
        for item in subset:
            trace = pipeline.ask(item["question"])
            if trace.error:
                continue
            ev = trace.evaluation
            is_ref = ev.is_refusal if ev else False
            e2e_true.append(bool(item["should_refuse"]))
            e2e_pred.append(is_ref)
            if not item["should_refuse"] and not is_ref:
                answerable_e2e_count += 1
                if ev and ev.citation_verified:
                    citation_ok_count += 1
            time.sleep(1.0)  # Gentle pacing for OpenRouter free tier

        if e2e_true:
            e2e_ref = compute_refusal_metrics(e2e_true, e2e_pred)
            e2e_summary = {
                "samples_evaluated": len(e2e_true),
                "citation_accuracy": round(
                    citation_ok_count / answerable_e2e_count, 4
                )
                if answerable_e2e_count
                else 0.0,
                "e2e_refusal_metrics": asdict(e2e_ref),
            }

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(dataset),
        "in_domain_count": sum(1 for d in dataset if not d["should_refuse"]),
        "out_of_domain_count": sum(1 for d in dataset if d["should_refuse"]),
        "translation_mode_used": translation_mode,
        "rerank_threshold_used": cfg.rerank_threshold,
        "recommended_threshold": recommended_tau,
        "recommended_threshold_objective": best_obj,
        "score_distribution": {
            "answerable_min": round(min(answerable_scores), 3) if answerable_scores else 0.0,
            "answerable_median": round(sorted(answerable_scores)[len(answerable_scores) // 2], 3)
            if answerable_scores
            else 0.0,
            "unanswerable_max": round(max(unanswerable_scores), 3) if unanswerable_scores else 0.0,
            "unanswerable_median": round(
                sorted(unanswerable_scores)[len(unanswerable_scores) // 2], 3
            )
            if unanswerable_scores
            else 0.0,
        },
        "ablation": ablation_summary,
        "e2e_summary": e2e_summary,
        "detailed_cases": detailed_cases,
    }

    cfg.eval_results_dir.mkdir(parents=True, exist_ok=True)
    cfg.benchmark_results_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
