"""Bridge the two-process CAD family runners to the common QA evaluator."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .inference import load_pairs

ORIGIN = {"cad": "CAD", "adacad": "AdaCAD", "cocoa": "CoCoA"}


def convert(raw_path, gold, dest, name):
    predictions = {}
    with raw_path.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["assigned_process"] != 0:
                continue
            i = row["input_index"]
            if i in predictions or i not in gold:
                raise ValueError(f"Unexpected or duplicate prediction {i}")
            text = row["string"]
            predictions[i] = (text[0] if isinstance(text, list) else text).strip()
    if predictions.keys() != gold.keys():
        raise ValueError(f"Expected {len(gold)} predictions, received {len(predictions)}")
    with dest.open("w", encoding="utf-8") as out:
        for i, item in gold.items():
            out.write(json.dumps(dict(item, method=name, prediction=predictions[i]),
                                 ensure_ascii=False) + "\n")


def predict_origin(args, tokenizer, name, source, output, context_len):
    repo = Path(__file__).resolve().parents[1] / ORIGIN[name]
    model_id = str(Path(args.model).resolve()) if Path(args.model).exists() else args.model
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent.resolve()) as temp:
        raw = Path(temp) / "raw.jsonl"
        converted = Path(temp) / "predictions.jsonl"
        gold = {}
        for ctx, prior in load_pairs(source):
            if any(len(tokenizer.encode(x["context_string"], add_special_tokens=True))
                   > context_len for x in (ctx, prior)):
                continue
            gold[ctx["input_index"]] = {k: ctx[k] for k in
                                        ("input_index", "gold_answers", "benchmark", "task_type")}
            if args.limit and len(gold) >= args.limit:
                break
        if not gold:
            raise ValueError(f"No eligible prompts in {source}")
        command = ["bash", "run_group_decode_fileio.sh", str(args.seed), args.gpus,
                   f"fin|{source.resolve()}", str(context_len + args.max_new_tokens),
                   str(context_len), str(args.max_new_tokens), "0.0"]
        if name != "cad":
            command.extend(["2", "no", "0"])
        env = dict(os.environ, MODEL_NAME=model_id, PYTHON=sys.executable,
                   CAD_INPUT_IDS=json.dumps(list(gold), separators=(",", ":")))
        subprocess.run([*command, str(raw)], check=True, cwd=repo, env=env)
        convert(raw, gold, converted, name)
        converted.replace(output)
    return len(gold)
