"""
QA evaluation entry point for Conflict-Aware Decoding.

Usage:
    python -m evaluation.unified_eval \
        --task_type qa \
        --gold_path data/SQA/nq.jsonl \
        --pred_path outputs/emd/nq.jsonl \
        --metrics em,f1,substring_em
"""

import argparse
import json

from evaluation.metrics.qa_metrics import evaluate_qa
from evaluation.utils import load_gold_data, load_pred_data


TASK_DEFAULTS = {
    "qa": {"metrics": ["em", "f1", "substring_em"]},
}


def run_evaluation(
    task_type: str,
    gold_path: str,
    pred_path: str,
    metrics: list = None,
    output_path: str = None,
) -> dict:
    """Run QA evaluation and return results dict."""
    if task_type != "qa":
        raise ValueError(f"Only QA evaluation is supported, got task_type={task_type!r}.")

    gold_list = load_gold_data(gold_path)
    pred_dict = load_pred_data(pred_path)

    if metrics is None:
        metrics = TASK_DEFAULTS["qa"]["metrics"]

    print(f"Task type:   {task_type}")
    print(f"Gold data:   {len(gold_list)} samples from {gold_path}")
    print(f"Predictions: {len(pred_dict)} entries from {pred_path}")
    print(f"Metrics:     {metrics}")
    print("-" * 60)

    results = evaluate_qa(gold_list, pred_dict, metrics)

    print("\n=== Results ===")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="QA evaluation for Conflict-Aware Decoding")
    parser.add_argument("--task_type", type=str, default="qa", choices=["qa"])
    parser.add_argument("--gold_path", type=str, required=True)
    parser.add_argument("--pred_path", type=str, required=True)
    parser.add_argument("--metrics", type=str, default=None,
                        help="Comma-separated QA metric names")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save JSON results")
    args = parser.parse_args()

    metrics = args.metrics.split(",") if args.metrics else None
    run_evaluation(args.task_type, args.gold_path, args.pred_path, metrics, args.output_path)


if __name__ == "__main__":
    main()
