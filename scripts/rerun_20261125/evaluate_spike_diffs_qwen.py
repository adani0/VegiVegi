"""Fit a Qwen binary head and Q/V adapters for exact-seven-day price spike scores."""

import argparse
import csv
from datetime import date, timedelta
import gzip
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_price_diffs_qwen import (
    CUTOFF, DATA, DATE, DIFFERENCES, ISSUE_END, ISSUE_START, LOCKED,
    MARKET, PRICE, ROOT, SEED, encode, prompt, score, sha256,
)
from qwen_levy_grpo import attach_adapters


VALIDATION_START = date(2025, 1, 1)
VALIDATION_LOCK = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/rolling_predictions.csv"


def order_by_lock(rows, file, issue_start, latest_resolution=None):
    lookup = {(row["item"], row[DATE]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate forecast origin in the Qwen query")
    result = []
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for reference in csv.DictReader(stream):
            if date.fromisoformat(reference[DATE]) < issue_start:
                continue
            if latest_resolution and date.fromisoformat(reference["resolved_at"]) >= latest_resolution:
                continue
            row = lookup.pop((reference["item"], reference[DATE]))
            assert row["resolved_at"] == reference["resolved_at"]
            assert row["spike_label"] == int(reference["spike_label"])
            assert math.isclose(row["actual_price"], float(reference["actual_price"]), abs_tol=1e-9, rel_tol=0)
            assert math.isclose(row["origin_price"], float(reference["origin_price"]), abs_tol=1e-9, rel_tol=0)
            result.append(row)
    if lookup:
        raise ValueError("Qwen forecast rows differ from the locked target cohort")
    return result


def read_examples():
    manifest = json.loads(DATA.with_name("manifest.json").read_text(encoding="utf-8"))
    if sha256(DATA) != manifest["sha256"]:
        raise ValueError("Price-difference panel differs from its manifest")
    weather = manifest["weather_columns"]
    assert manifest["new_columns"] == DIFFERENCES and len(weather) == 18
    train_2025, validation, train_2026, test = [], [], [], []
    with gzip.open(DATA, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            issue = date.fromisoformat(row[DATE])
            if issue < ISSUE_START or issue > ISSUE_END or not row["target_price"]:
                continue
            outcome = date.fromisoformat(row["target_date"])
            assert outcome == issue + timedelta(days=7)
            actual = float(row["target_price"])
            origin = float(row[PRICE])
            label = int(actual >= origin * 1.2)
            assert label == int(float(row["spike20"]))
            assert actual > 0 and origin > 0
            assert all(math.isfinite(float(row[key])) for key in [*weather, *DIFFERENCES])
            text = prompt(row, issue, weather, include_differences=True)
            text = text.replace(
                "Predict wholesale log price change in seven calendar days.",
                "Predict whether wholesale price increases at least 20 percent in seven calendar days.",
                1,
            ).replace("Predicted log price change:", "Probability of that price spike:", 1)
            example = {
                "item": row["item"], DATE: row[DATE], "resolved_at": row["target_date"],
                "origin_price": origin, "actual_price": actual, "spike_label": label, "prompt": text,
            }
            if outcome < VALIDATION_START:
                train_2025.append(example)
            if outcome < CUTOFF:
                train_2026.append(example)
                if issue >= VALIDATION_START:
                    validation.append(example)
            if issue >= CUTOFF:
                test.append(example)
    validation = order_by_lock(validation, VALIDATION_LOCK, VALIDATION_START, CUTOFF)
    test = order_by_lock(test, LOCKED, CUTOFF)
    assert len(train_2026) == 12048 and len(test) == 1099
    assert all(row["resolved_at"] < VALIDATION_START.isoformat() for row in train_2025)
    assert all(row["resolved_at"] < CUTOFF.isoformat() for row in train_2026)
    return train_2025, validation, train_2026, test, weather, manifest["sha256"]


def fit_model(model, head, tokens, masks, labels, args, fold):
    adapters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trained = [*adapters, *head.parameters()]
    optimizer = torch.optim.AdamW(
        [{"params": adapters, "lr": 5e-5}, {"params": head.parameters(), "lr": 5e-4}],
        weight_decay=.01,
    )
    records = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        order = torch.randperm(len(labels), device=labels.device)
        for step, batch in enumerate(order.split(args.batch_size), start=1):
            optimizer.zero_grad(set_to_none=True)
            logit = score(model, head, tokens[batch], masks[batch])
            loss = F.binary_cross_entropy_with_logits(logit, labels[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            if step % 50 == 0:
                print(f"{fold} epoch {epoch}: {min(step * args.batch_size, len(labels))} training rows", flush=True)
        record = {"epoch": epoch, "updates": step, "binary_cross_entropy": total_loss / len(labels),
                  "seconds": round(time.monotonic() - start, 2)}
        records.append(record)
        print(fold, record, flush=True)
    assert any(parameter.detach().ne(0).any().item() for name, parameter in model.named_parameters()
               if name.endswith(".up"))
    return records


def train_and_score(train, query, fold, cutoff, args, tokenizer, device):
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    train_tokens, train_masks = encode(train, tokenizer, device)
    test_tokens, test_masks = encode(query, tokenizer, device)
    labels = torch.tensor([row["spike_label"] for row in train], dtype=torch.float32, device=device)
    prevalence = float(labels.mean())
    assert 0 < prevalence < 1
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    assert len(attach_adapters(torch, model, rank=8, layers=2)) == 4
    head = torch.nn.Linear(model.config.hidden_size, 1, device=device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.constant_(head.bias, math.log(prevalence / (1 - prevalence)))
    print(f"{fold}: {len(train)} train ({int(labels.sum())} positives), {len(query)} eval, "
          f"{train_tokens.shape[1]} padded train tokens", flush=True)
    trace = fit_model(model, head, train_tokens, train_masks, labels, args, fold)
    model.eval()
    estimates = []
    with torch.inference_mode():
        for start in range(0, len(query), args.batch_size):
            stop = start + args.batch_size
            estimates.extend(score(model, head, test_tokens[start:stop], test_masks[start:stop]).sigmoid().tolist())
    assert len(estimates) == len(query) and all(math.isfinite(value) and 0 <= value <= 1 for value in estimates)
    with (args.out / f"{fold}_scores.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = [key for key in query[0] if key != "prompt"]
        writer = csv.DictWriter(file, fieldnames=[*fields, "score_qwen"])
        writer.writeheader()
        for row, value in zip(query, estimates, strict=True):
            writer.writerow({key: row[key] for key in fields} | {"score_qwen": value})
    torch.save(
        {"adapters": {name: param.detach().cpu() for name, param in model.named_parameters()
                      if param.requires_grad},
         "head": {name: param.detach().cpu() for name, param in head.state_dict().items()}},
        args.out / f"{fold}_adapter_and_binary_head.pt",
    )
    record = {
        "cutoff": cutoff.isoformat(), "last_training_target": max(row["resolved_at"] for row in train),
        "train_rows": len(train), "train_positives": int(labels.sum()),
        "evaluation_rows": len(query), "evaluation_positives": sum(row["spike_label"] for row in query),
        "first_eval_origin": min(row[DATE] for row in query), "last_eval_origin": max(row[DATE] for row in query),
        "last_eval_target": max(row["resolved_at"] for row in query), "trace": trace,
        "seconds": round(time.monotonic() - started, 2),
    }
    print(fold, record, flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=48)
    args = cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for the Qwen direct classifier")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="right")
    train_2025, validation, train_2026, test, weather, dataset_digest = read_examples()
    protocol = {
        "model_snapshot": args.model.name, "model": "Qwen2.5-0.5B-Instruct",
        "objective": "unweighted binary cross-entropy of true price at least 1.20 times issue price at exact day +7",
        "scope": "one pooled four-crop binary classifier for each independent training cutoff",
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": SEED,
        "lora_rank": 8, "attention_adapters": "q_proj and v_proj, final two attention layers",
        "trainable_head": "scalar linear classification head initialized to training-prevalence logit",
        "learning_rates": {"lora": 5e-5, "head": 5e-4}, "score": "sigmoid of learned spike logit",
        "feature_prices": [PRICE, *MARKET, *DIFFERENCES], "feature_weather": weather,
        "feature_calendar": ["crop", "month", "weekday"],
        "cutoff_selection": "none; writes unthresholded validation and test scores",
        "test_used_for_fit": False, "validation_used_for_2025_fit": False,
        "dataset_sha256": dataset_digest, "validation_lock_sha256": sha256(VALIDATION_LOCK),
        "test_lock_sha256": sha256(LOCKED), "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    protocol["validation"] = train_and_score(train_2025, validation, "validation", VALIDATION_START,
                                            args, tokenizer, device)
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    torch.cuda.empty_cache()
    protocol["test"] = train_and_score(train_2026, test, "test", CUTOFF, args, tokenizer, device)
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
