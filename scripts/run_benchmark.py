"""Run offline ablation study & threshold calibration on the Golden Dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.offline_eval import run_ablation_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChessRuleRAG offline benchmark.")
    parser.add_argument(
        "--llm-translate",
        action="store_true",
        help="Use Gemini LLM for query translation during benchmark (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="Also run end-to-end LLM generation + citation + 2-layer refusal check.",
    )
    parser.add_argument(
        "--max-e2e",
        type=int,
        default=10,
        help="Max samples for E2E generation check (0 = all).",
    )
    args = parser.parse_args()

    result = run_ablation_benchmark(
        use_llm_translation=args.llm_translate,
        run_e2e_generation=args.e2e,
        max_e2e_samples=args.max_e2e,
    )

    print("\n=== CHESSRULERAG ABLATION BENCHMARK ===")
    print(
        f"Dataset: {result['dataset_size']} câu "
        f"({result['in_domain_count']} trong luật FIDE | {result['out_of_domain_count']} ngoài tài liệu)"
    )
    print(
        f"Score distribution (Reranker): Answerable min={result['score_distribution']['answerable_min']} "
        f"median={result['score_distribution']['answerable_median']} | "
        f"Unanswerable median={result['score_distribution']['unanswerable_median']} "
        f"max={result['score_distribution']['unanswerable_max']}"
    )
    print(
        f"Threshold used: {result['rerank_threshold_used']} | "
        f"Recommended optimal threshold: {result['recommended_threshold']}"
    )
    print()
    header = f"{'Cấu hình':40s} | {'Hit@5':6s} | {'MRR@5':6s} | {'Rec@5':6s} | {'RefF1':6s} | {'FRR':6s} | {'ms':6s}"
    print(header)
    print("-" * len(header))
    for row in result["ablation"]:
        print(
            f"{row['config']:40s} | "
            f"{row['hit_rate_at_5']:6.3f} | "
            f"{row['mrr_at_5']:6.3f} | "
            f"{row['recall_at_5']:6.3f} | "
            f"{row['refusal_f1']:6.3f} | "
            f"{row['false_refusal_rate']:6.3f} | "
            f"{row['avg_retrieval_ms']:6.1f}"
        )

    fails = [c for c in result["detailed_cases"] if not c["passed"]]
    print(f"\nDetailed cases needing attention ({len(fails)}/{len(result['detailed_cases'])}):")
    for f in fails[:15]:
        print(
            f"  [{f['id']}] {f['status']:24s} | score={f['max_rerank_score']:6.2f} | "
            f"exp={f['expected_articles']} | got={f['top3_retrieved']} | q={f['question'][:50]}"
        )


if __name__ == "__main__":
    main()
