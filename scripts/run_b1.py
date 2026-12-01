"""CLI entry for B1 pipeline."""
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import argparse
from pathlib import Path

from aviation_b1.config import B1Config
from aviation_b1.run import run_b1_pipeline
from aviation_b1.evaluate import evaluate_b1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden", type=Path, default=B1Config().golden_path)
    p.add_argument("--corpus", type=Path, default=B1Config().corpus_path)
    p.add_argument("--output-dir", type=Path, default=B1Config().output_dir)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--no-extraction", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Limit N first records (sanity)")
    args = p.parse_args()

    cfg = B1Config(
        corpus_path=args.corpus,
        golden_path=args.golden,
        output_dir=args.output_dir,
        index_dir=args.output_dir / "index",
        top_k=args.top_k,
        do_extraction=not args.no_extraction,
    )

    print(f"B1 — endpoint {cfg.llm_base_url}, model {cfg.llm_model}")
    run_result = run_b1_pipeline(cfg, limit=args.limit)
    print(f"Predictions: {run_result['predictions_path']}")

    metrics_path = cfg.output_dir / cfg.b1_metrics_filename
    metrics = evaluate_b1(cfg, Path(run_result["predictions_path"]), metrics_path)

    print("\n=== B1 metrics ===")
    print(f"Retrieval Recall@5:  {metrics['retrieval']['metrics']['recall_at_k']['mean']:.3f}")
    print(f"Retrieval nDCG@5:    {metrics['retrieval']['metrics']['binary_ndcg_at_k']['mean']:.3f}")
    print(f"Attributed F1:       {metrics['answer']['attributed_f1']['mean']:.3f}")
    print(f"Refusal accuracy:    {metrics['answer']['refusal_accuracy']['mean']:.3f}")
    print(f"Hallucinated recs:   {metrics['answer']['hallucinated_recommendation_rate']['mean']:.3f}")
    print(f"Avg latency (ms):    {metrics['answer']['latency_ms']['mean']:.0f}")


if __name__ == "__main__":
    main()