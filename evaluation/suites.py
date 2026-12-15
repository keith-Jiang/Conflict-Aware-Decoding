"""Score saved suite predictions without loading a model."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.metrics.qa_metrics import evaluate_qa
from evaluation.utils import load_gold_data, load_pred_data

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "sqa": {"nq": "nq", "triviaqa": "triviaqa", "hotpotqa": "hotpotqa"},
    "tristate": {"correction": "C_right_P_wrong", "resistance": "C_wrong_P_right",
                 "agreement": "C_right_P_right"},
    "clasheval": {"correction": "correct_context", **{
        f"strength_{i:02}": f"strength_{i:02}" for i in range(1, 11)
    }},
}
MODEL_SPLITS = ("Meta-Llama-3-8B", "Meta-Llama-3-8B-Instruct", "Mistral-7B",
                "Mistral-7B-Instruct", "gemma-2-9b", "gemma-2-9b-instruct")
METRICS = ("em", "f1")


def data_path(root, suite, split):
    if suite == "tristate":
        if split not in MODEL_SPLITS:
            raise ValueError("Specify --split using the matching model directory in data/TriState")
        return root / "TriState" / split
    return root / ("SQA" if suite == "sqa" else "ClashEval")


def combine(scores, pooled=False):
    weights = [s["total"] if pooled else 1 for s in scores]
    return {m: sum(s[m] * w for s, w in zip(scores, weights)) / sum(weights) for m in METRICS}


def summarize(suite, scores):
    if suite == "sqa":
        return {"macro": combine(list(scores.values()))}
    if suite == "tristate":
        return {"cr": combine([scores["correction"], scores["resistance"]])}
    strengths = [s for k, s in scores.items() if k.startswith("strength_")]
    resistance = combine(strengths, pooled=True)
    return {"resistance": resistance, "average": combine([scores["correction"], resistance])}


def score_directory(dest, report, data):
    suite = report["suite"]
    folder = data_path(data, suite, report.get("split"))
    scores, coverage = {}, {}
    for key, stem in SPLITS[suite].items():
        path = dest / (key + ".jsonl")
        predictions = load_pred_data(path)
        with path.open(encoding="utf-8") as stream:
            count = sum(1 for line in stream if line.strip())
        expected = report.get("counts", {}).get(key, report.get("scores", {}).get(key, {}).get("total"))
        if not count or count != len(predictions) or count != expected:
            raise ValueError(f"{path}: expected {expected} unique predictions, got {len(predictions)}")
        digest = hashlib.sha256(json.dumps(sorted(predictions)).encode()).hexdigest()
        if report.get("coverage", {}).get(key, digest) != digest:
            raise ValueError(f"Prediction IDs changed in {path}")
        coverage[key] = digest
        gold = [r for r in load_gold_data(folder / (stem + ".jsonl"))
                if r["input_index"] in predictions]
        if {r["input_index"] for r in gold} != predictions.keys() or len(gold) != count:
            raise ValueError(f"Prediction IDs do not match the dataset for {path}")
        scores[key] = evaluate_qa(gold, predictions, METRICS)
    report.update(scores=scores, summary=summarize(suite, scores), coverage=coverage)
    output = dest / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(dest, report["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SPLITS, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("directories", type=Path, nargs="+", help="One or more method directories")
    args = parser.parse_args()
    for dest in args.directories:
        meta = dest / "metrics.json"
        if not meta.is_file():
            parser.error(f"No completed inference report in {dest}")
        report = json.loads(meta.read_text(encoding="utf-8"))
        if report["suite"] != args.suite:
            parser.error(f"{dest} contains {report['suite']} results, expected {args.suite}")
        score_directory(dest, report, args.data)


if __name__ == "__main__":
    main()
