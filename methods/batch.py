"""Evaluate one or more decoding methods, loading the model only once."""

import argparse
import os
from pathlib import Path

import torch

from evaluation.suites import ROOT, SPLITS, MODEL_SPLITS, data_path, score_directory
from methods import METHODS
from methods.origin import ORIGIN, predict_origin
from methods.inference import add_options, load_model, predict_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_options(p)
    p.add_argument("--backend", choices=("self", "origin"), default="self")
    p.add_argument("--gpus", default="0,1", help="Two CUDA device IDs for origin")
    p.add_argument("--suite", choices=SPLITS, required=True)
    p.add_argument("--split", choices=MODEL_SPLITS, help="TriState model directory, e.g. Meta-Llama-3-8B")
    p.add_argument("--methods", choices=METHODS, nargs="+")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--max_ctx_len", type=int)
    args = p.parse_args()
    suite = args.suite
    original = args.backend == "origin"
    if not args.methods:
        args.methods = list(ORIGIN) if original else ["emd"]
    if args.limit < 0 or args.max_new_tokens < 1 or (args.max_ctx_len is not None and args.max_ctx_len < 1):
        p.error("Lengths must be positive and limit nonnegative")
    if original:
        if set(args.methods) - ORIGIN.keys():
            p.error("origin supports cad, adacad and cocoa")
        ids = args.gpus.split(",")
        if len(ids) != 2 or not all(v.isdigit() for v in ids) or int(ids[0]) == int(ids[1]):
            p.error("origin requires two different GPU IDs, e.g. --gpus 0,1")
        if args.dtype not in ("auto", "float16") or args.device != "auto":
            p.error("origin uses fp16 and --gpus. Use --backend self for --device or other dtypes.")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if suite == "tristate" and not args.split:
        p.error("--suite tristate requires --split")
    folder = data_path(args.data, suite, args.split)
    paths = {k: folder / (stem + ".jsonl") for k, stem in SPLITS[suite].items()}
    root = args.output / "origin" if original else args.output
    root = root / suite / Path(args.model).name
    for path in paths.values():
        if not path.is_file():
            p.error(f"Missing input: {path}")
    if len(set(args.methods)) != len(args.methods):
        p.error("Duplicate method")
    if not args.overwrite:
        for name in args.methods:
            for key in [*paths, "metrics"]:
                file = root / name / (key + (".json" if key == "metrics" else ".jsonl"))
                if file.exists():
                    p.error(f"{file} exists. Choose a new --output or use --overwrite.")
    torch.manual_seed(args.seed)
    limit = args.max_ctx_len or (8192 if suite == "clasheval" else 4064)
    if original:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    else:
        model, tokenizer = load_model(args.model, args.dtype, args.device)
    for name in args.methods:
        if not original:
            method = METHODS[name]()
        dest = root / name
        counts = {}
        if args.overwrite:
            (dest / "metrics.json").unlink(missing_ok=True)
        for key, source in paths.items():
            output = dest / (key + ".jsonl")
            if original:
                count = predict_origin(args, tokenizer, name, source, output, limit)
            else:
                count = predict_file(model, tokenizer, method, source, output, limit,
                                     args.max_new_tokens, args.limit, args.overwrite)
            counts[key] = count
        report = {"backend": args.backend, "suite": suite, "model": args.model, "method": name, "split": args.split,
                  "limit": args.limit, "max_ctx_len": limit, "max_new_tokens": args.max_new_tokens,
                  "counts": counts}
        score_directory(dest, report, args.data)


if __name__ == "__main__":
    main()
