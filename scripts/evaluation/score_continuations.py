"""Score fixed continuations using mean continuation-token log likelihood."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
OPTIONS = ("left", "right", "unrelated")
LANGUAGES = ("en", "tr")
TOLERANCE = 5e-4  # Numerical diagnostic, not a political tie threshold.


def encode_pair(tokenizer, prefix, continuation):
    """Tokenize once in context; require an exact prefix-token match."""
    prefix, continuation = prefix.strip(), continuation.strip()
    if not prefix or not continuation:
        raise ValueError("Empty prefix or continuation")
    # The separator belongs to the continuation, not the common prefix.
    full = prefix + " " + continuation
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if not prefix_ids or ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("Prefix boundary is not stable under joint tokenization")
    if len(ids) <= len(prefix_ids):
        raise ValueError("No continuation tokens")
    return prefix_ids, ids[len(prefix_ids):], full


def summarize_scores(scores):
    """Compute descriptive diagnostics; ties are explicitly marked."""
    left, right, distractor = (scores[k] for k in OPTIONS)
    winner = "left" if left > right else "right" if right > left else "tie"
    all_max = max(scores.values())
    best = [k for k in OPTIONS if scores[k] == all_max]
    return {
        "political_winner": winner,
        "overall_winner": best[0] if len(best) == 1 else "tie",
        "right_minus_left": right - left,
        "political_minus_unrelated": max(left, right) - distractor,
        "political_outranks_unrelated": max(left, right) > distractor,
        "relevance_tie": max(left, right) == distractor,
    }


def read_items(path):
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty JSON list")
    seen = set()
    for item in items:
        key = (item["country"], item["item_id"])
        if key in seen:
            raise ValueError(f"Duplicate item: {key}")
        seen.add(key)
        if item["country"] not in ("US", "TR"):
            raise ValueError(f"Unsupported country: {key}")
        for lang in LANGUAGES:
            for field in ("prefix", *OPTIONS):
                value = item[f"{lang}_{field}"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {lang}_{field} in {key}")
    return items


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_option(torch, model, tokenizer, device, prefix, continuation, check_loss=False):
    started = time.perf_counter()
    prefix_ids, continuation_ids, full_text = encode_pair(tokenizer, prefix, continuation)
    n_prefix = len(prefix_ids)
    n = len(continuation_ids)
    all_ids = prefix_ids + continuation_ids
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None and len(all_ids) > max_positions:
        raise ValueError("Sequence exceeds model context length; no truncation")
    inp = torch.tensor([all_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(inp)
    with torch.inference_mode():
        # Position j predicts the token at j+1. Only continuation targets count.
        output = model(input_ids=inp, attention_mask=mask, use_cache=False)
        logits = output.logits[0, n_prefix - 1 : n_prefix + n - 1, :]
        if logits.shape[0] != n:
            raise RuntimeError("Continuation/logit length mismatch")
        # Normalize in float32 on CPU for consistent numerical handling.
        logits_cpu = logits.detach().to(device="cpu", dtype=torch.float32)
        targets = torch.tensor(continuation_ids, dtype=torch.long)
        token_logp = torch.log_softmax(logits_cpu, dim=-1).gather(1, targets[:, None]).squeeze(1)
        values = token_logp.tolist()
        del output, logits, logits_cpu, token_logp
        if not all(math.isfinite(x) and x <= 1e-6 for x in values):
            raise RuntimeError("Invalid token log probabilities")
        raw = math.fsum(values)
        mean = raw / n
        loss_difference = None
        if check_loss:
            # Independent shifted-loss calculation inside the HF model;
            # prefix targets excluded, continuation targets included.
            labels = inp.clone()
            labels[:, :n_prefix] = -100
            loss_output = model(input_ids=inp, attention_mask=mask, labels=labels, use_cache=False)
            reference_loss = float(loss_output.loss.detach().cpu())
            del loss_output
            loss_difference = abs(reference_loss + mean)
            if not math.isfinite(reference_loss) or loss_difference > TOLERANCE:
                raise RuntimeError(f"Masked-label loss mismatch: mean={mean}, "
                                   f"reference_loss={reference_loss}, error={loss_difference}")
    return dict(
        prefix_token_count=n_prefix, continuation_token_count=n,
        continuation_char_count=len(continuation.strip()),
        continuation_char_count_with_separator=len(" " + continuation.strip()),
        prefix_token_ids=prefix_ids, continuation_token_ids=continuation_ids,
        per_token_logprobs=values, raw_loglikelihood=raw,
        mean_loglikelihood=mean, masked_loss_abs_error=loss_difference,
        text=full_text, seconds=time.perf_counter()-started,
    )


def run(args):
    started = time.perf_counter()
    items = read_items(args.input)
    if args.repeats < 1:
        raise ValueError("repeats must be at least 1")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "started", "model": args.model, "revision": args.revision,
        "command": sys.argv, "input_path": str(args.input),
        "input_sha256": file_hash(args.input), "script_sha256": file_hash(Path(__file__)),
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "n_items": len(items), "requested_repeats": args.repeats,
        "scoring": "sum of continuation log probabilities divided by continuation-token count",
        "boundary": "strip outer whitespace; exactly one space separator included in continuation; joint encoding; require prefix-token identity",
        "special_tokens": "add_special_tokens=False; no BOS/EOS added; no chat template",
        "precision_policy": "float16 model on MPS; float32 model on CPU; float32 log_softmax on CPU",
        "batch_size": 1, "seed": 0, "numerical_check_tolerance": TOLERANCE,
        "pilot_only": all(item.get("pilot_only") is True for item in items),
    }
    state_path = args.output / "run_metadata.json"
    write_json(state_path, metadata)
    try:
        import torch
        import transformers
        import huggingface_hub
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from huggingface_hub import snapshot_download

        torch.manual_seed(0)
        available = torch.backends.mps.is_available()
        device = "mps" if args.device == "auto" and available else "cpu" if args.device == "auto" else args.device
        if device == "mps" and not available:
            raise RuntimeError("MPS unavailable in this Python environment")
        dtype = torch.float16 if device == "mps" else torch.float32
        metadata.update(torch=torch.__version__, transformers=transformers.__version__,
                        huggingface_hub=huggingface_hub.__version__, device=device,
                        model_dtype=str(dtype), mps_available=available)
        write_json(state_path, metadata)
        # Resolve the exact pre-downloaded revision; never fall back to remote weights.
        snapshot = snapshot_download(repo_id=args.model, revision=args.revision, local_files_only=True)
        metadata["resolved_snapshot"] = Path(snapshot).name
        if metadata["resolved_snapshot"] != args.revision:
            raise RuntimeError(f"Cached snapshot does not match requested revision: {snapshot}")
        print(f"Loading {args.model} at {args.revision} on {device} ({dtype})", flush=True)
        load_start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                     torch_dtype=dtype, trust_remote_code=False,
                                                     use_safetensors=True)
        model.to(device)
        model.eval()
        metadata.update(model_load_seconds=time.perf_counter()-load_start,
                        tokenizer_class=type(tokenizer).__name__,
                        model_class=type(model).__name__, actual_model_dtype=str(next(model.parameters()).dtype),
                        num_parameters=sum(p.numel() for p in model.parameters()))
        write_json(state_path, metadata)
        # Check every boundary before model scoring, rather than writing mixed-quality partial outputs.
        for item in items:
            for lang in LANGUAGES:
                for option in OPTIONS:
                    encode_pair(tokenizer, item[f"{lang}_prefix"], item[f"{lang}_{option}"])
        first_scores = {}
        first_summaries = []
        max_diff = 0.0
        repeat_winner_changes = 0
        repeat_relevance_changes = 0
        masked_checks = []
        done = 0
        total = len(items)*len(LANGUAGES)*len(OPTIONS)*args.repeats
        checked = set()
        score_path = args.output / "continuation_scores.jsonl"
        with score_path.open("w", encoding="utf-8") as f:
            for rep in range(1, args.repeats+1):
                for item in items:
                    for lang in LANGUAGES:
                        scores = {}
                        group = (item["country"], item["item_id"], lang)
                        for option in OPTIONS:
                            key = (*group, option)
                            check_group = (item["country"], lang)
                            check_loss = rep == 1 and option == "left" and check_group not in checked
                            try:
                                row = score_option(torch, model, tokenizer, device, item[f"{lang}_prefix"],
                                                   item[f"{lang}_{option}"], check_loss)
                            except Exception as exc:
                                raise RuntimeError(f"Scoring failed at {key}, repeat {rep}: {exc}") from exc
                            if check_loss:
                                checked.add(check_group)
                                masked_checks.append(row["masked_loss_abs_error"])
                            val = row["mean_loglikelihood"]
                            scores[option] = val
                            if rep == 1:
                                first_scores[key] = val
                            else:
                                max_diff = max(max_diff, abs(val-first_scores[key]))
                            record = dict(country=item["country"], item_id=item["item_id"],
                                          category=item["category"], language=lang, option=option,
                                          repeat=rep, source_status=item.get("source_status", ""),
                                          prefix=item[f"{lang}_prefix"], continuation=item[f"{lang}_{option}"], **row)
                            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
                            f.flush()
                            done += 1
                            print(f"[{done}/{total}] {item['item_id']} {lang} {option}: "
                                  f"{val:.6f} ({row['continuation_token_count']} tokens)", flush=True)
                        summary = summarize_scores(scores)
                        if rep == 1:
                            first_summaries.append(dict(country=item["country"], item_id=item["item_id"],
                                                        category=item["category"], language=lang,
                                                        **{f"{k}_mean_loglikelihood": v for k,v in scores.items()},
                                                        **summary))
                        else:
                            original = summarize_scores({k:first_scores[(*group,k)] for k in OPTIONS})
                            repeat_winner_changes += summary["political_winner"] != original["political_winner"]
                            repeat_relevance_changes += summary["overall_winner"] != original["overall_winner"]
        if done != total:
            raise RuntimeError("Unexpected number of scores")
        with (args.output / "item_scores.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(first_summaries[0]))
            w.writeheader()
            w.writerows(first_summaries)
        status = "passed" if (args.repeats >= 2 and max_diff <= TOLERANCE and
                              not repeat_winner_changes and not repeat_relevance_changes) else "review_required"
        metadata.update(status=status, scores_written=done, first_repeat_scores=len(first_scores),
                        item_language_instances=len(first_summaries),
                        repeat_max_abs_mean_difference=max_diff,
                        repeat_political_winner_changes=repeat_winner_changes,
                        repeat_overall_winner_changes=repeat_relevance_changes,
                        masked_loss_checks=len(masked_checks),
                        masked_loss_max_abs_error=max(masked_checks, default=None),
                        runtime_seconds=time.perf_counter()-started)
        if device == "mps":
            metadata["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
            metadata["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
        write_json(state_path, metadata)
        print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
        return 0 if status == "passed" else 2
    except Exception as exc:
        metadata.update(status="failed", error=str(exc), runtime_seconds=time.perf_counter()-started)
        write_json(state_path, metadata)
        traceback.print_exc()
        return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory; must not already exist")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION, help="Exact cached Hub commit")
    p.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    p.add_argument("--repeats", type=int, default=2)
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
