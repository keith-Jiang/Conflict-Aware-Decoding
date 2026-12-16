"""Run a decoding method over a file of paired prompts."""

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from . import METHODS


def load_pairs(path):
    groups = {}
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            idx, branch = row["input_index"], row["assigned_process"]
            pair = groups.setdefault(idx, {})
            if branch not in (0, 1) or branch in pair or not row["context_string"].strip():
                raise ValueError(f"{path}:{line_no}: invalid or duplicate branch for {idx}")
            pair[branch] = row
    for idx, pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f"{path}: missing paired prompt for {idx}")
        yield pair[0], pair[1]


def build_batch_inputs(tokenizer, prompts, max_ctx_len, device):
    """Tokenize a batch of raw prompts."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(
            prompts, padding=True, return_tensors="pt",
            truncation=True, max_length=max_ctx_len,
            add_special_tokens=True, return_token_type_ids=False,
        ).to(device)
    finally:
        tokenizer.padding_side = orig_padding_side
    return inputs


def build_single_input(tokenizer, prompt, max_ctx_len, device):
    """Tokenize a single raw prompt."""
    return tokenizer(
        prompt, return_tensors="pt",
        truncation=True, max_length=max_ctx_len,
        add_special_tokens=True, return_token_type_ids=False,
    ).to(device)


def get_eos_token_ids(model, tokenizer):
    """Collect all token ids that should terminate generation.

    Merges `model.generation_config.eos_token_id` (which may be an int or a
    list, e.g. Qwen2.5-Instruct's `<|im_end|>` + `<|endoftext|>`) with
    `tokenizer.eos_token_id`.
    """
    ids = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, (list, tuple)):
            ids.update(gen_eos)
        else:
            ids.add(gen_eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def create_decode_cache(model, input_ids, max_new_tokens):
    """Allocate enough static cache space for Gemma 2 token-by-token decoding."""
    if getattr(model.config, "model_type", None) != "gemma2":
        return None

    from transformers.cache_utils import HybridCache

    return HybridCache(
        model.config,
        max_batch_size=input_ids.shape[0],
        max_cache_len=input_ids.shape[1] + max_new_tokens,
        device=input_ids.device,
        dtype=model.dtype,
    )


def get_cache_position(input_ids, cache):
    """Gemma 2 needs explicit positions when using its fixed-size HybridCache."""
    if cache is None:
        return None
    return torch.arange(input_ids.shape[1], device=input_ids.device)


def get_decode_model_inputs(input_ids, attention_mask, past_kv, cache_position):
    """Request only the final distribution during custom token-by-token decoding."""
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "past_key_values": past_kv,
        "use_cache": True,
        "return_dict": True,
    }
    if cache_position is not None:
        inputs["cache_position"] = cache_position
    # Current decoder-only models support this argument and otherwise
    # materialize [batch, prompt_len, vocab] on the first step. That can add
    # gigabytes for long prompts although every custom decoder uses only -1.
    inputs["logits_to_keep"] = 1
    return inputs


def greedy_generate(model, tokenizer, prompt, max_new_tokens, max_ctx_len):
    inputs = build_single_input(
        tokenizer, prompt, max_ctx_len, model.device,
    )
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
    generated = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


@torch.inference_mode()
def generate(model, tokenizer, method, ctx, prior, max_new_tokens=32, max_ctx_len=4064):
    if method.name == "grd":
        method.reset()
    if method.name in {"greedy", "greedy_no_ctx"}:
        prompt = ctx if method.name == "greedy" else prior
        return greedy_generate(model, tokenizer, prompt, max_new_tokens, max_ctx_len)

    batch = build_batch_inputs(tokenizer, [ctx, prior], max_ctx_len, model.device)
    ids, mask = batch.input_ids, batch.attention_mask
    cache = create_decode_cache(model, ids, max_new_tokens)
    position = get_cache_position(ids, cache)
    eos = get_eos_token_ids(model, tokenizer)
    if method.name == "cocoa":
        method.eos_lock_ids = sorted(eos)
    generated = []
    for _ in range(max_new_tokens):
        out = model(**get_decode_model_inputs(ids, mask, cache, position))
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        if method.name not in {"emd", "grd", "cocoa"}:
            logits = logits - logits.logsumexp(dim=-1, keepdim=True)
        scores = method.get_next_token_logits(logits[:1], logits[1:])
        best, token = scores[0].max(dim=-1)
        if not torch.isfinite(best):
            raise ValueError(f"Invalid token scores for {method.name}")
        token_id = token.item()
        if token_id in eos:
            break
        generated.append(token_id)
        ids = token.to(model.device).reshape(1, 1).expand(2, 1)
        mask = torch.cat([mask, mask.new_ones((2, 1))], dim=1)
        if position is not None:
            position = position[-1:] + 1
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def load_model(model_id, dtype="auto", device="auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "auto" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        dtype = "float32" if device == "cpu" else "float16"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"device_map": "auto"} if device == "auto" else {}
    attention = "eager" if "gemma" in str(model_id).lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=getattr(torch, dtype),
        attn_implementation=os.environ.get("ATTN_IMPL", attention), **kwargs,
    )
    if device != "auto":
        model.to(device)
    return model.eval(), tokenizer


def predict_file(model, tokenizer, method, source, output, max_ctx_len=4064,
                 max_new_tokens=32, limit=0, overwrite=False):
    output = Path(output)
    if output.resolve() == Path(source).resolve():
        raise ValueError("Input and output must be different files")
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists. Use --overwrite or a different output path.")
    if min(max_ctx_len, max_new_tokens) < 1 or limit < 0:
        raise ValueError("Lengths must be positive and limit nonnegative")
    output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    temp_file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                   suffix=".partial", delete=False)
    temp = Path(temp_file.name)
    kept = skipped = 0
    try:
        with temp_file as f:
            for ctx, prior in tqdm(load_pairs(source), desc=f"{method.name}/{Path(source).stem}"):
                prompts = [r["context_string"] for r in (ctx, prior)]
                if any(len(tokenizer.encode(p, add_special_tokens=True)) > max_ctx_len for p in prompts):
                    skipped += 1
                    continue
                pred = generate(model, tokenizer, method, *prompts, max_new_tokens, max_ctx_len)
                row = {k: ctx[k] for k in ("input_index", "gold_answers", "benchmark", "task_type")}
                row.update(prediction=pred, method=method.name)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                if limit and kept == limit:
                    break
        if not kept:
            raise ValueError(f"No eligible prompts in {source}")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{kept} predictions, {skipped} overlength pairs skipped")
    return kept


def add_options(parser):
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Eligible pairs per file (0 = all)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--method", choices=METHODS, default="emd")
    parser.add_argument("--max_ctx_len", type=int, default=4064)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, args.dtype, args.device)
    predict_file(model, tokenizer, METHODS[args.method](), args.input_path, args.output_path,
                 args.max_ctx_len, args.max_new_tokens, args.limit, args.overwrite)


if __name__ == "__main__":
    main()
