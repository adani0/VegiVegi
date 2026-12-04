"""Fit Qwen adapters for seven-calendar-day wholesale price regression."""

import argparse
import csv
from datetime import date, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_levy_grpo import attach_adapters


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/at_four_crop_exact7_weather_diffs_v01/national_exact7_weather_diffs_2016_2026.csv.gz"
LOCKED = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/fixed_2026_predictions.csv"
DATE = "경매일자"
PRICE = "가격_원kg"
ISSUE_START = date(2016, 2, 5)
CUTOFF = date(2026, 1, 1)
ISSUE_END = date(2026, 11, 24)
DIFFERENCES = [f"price_diff_obs{lag}" for lag in (1, 3, 5, 7)]
CROPS = {"배추": "cabbage", "무": "radish", "양파": "onion", "대파": "green onion"}
MARKET = ["거래물량_kg", "n_markets", "volume_vs_past28", "fraction_up_five_pct_7d",
          "mix_7d", "within_market_price_7d"]
SEED = 52


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def number(row, key, format_spec):
    text = row[key]
    if not text:
        return "NA"
    value = float(text)
    if not math.isfinite(value):
        return "NA"
    return format(value, format_spec)


def prompt(row, issue_date, weather, include_differences):
    market = ",".join(number(row, key, ".4g") for key in MARKET)
    conditions = ",".join(number(row, key, ".3g") for key in weather)
    weather_line = f"Weather through three days earlier: {conditions}.\n" if weather else ""
    difference_line = ""
    if include_differences:
        differences = ",".join(number(row, key, ".1f") for key in DIFFERENCES)
        difference_line = f"Trading day price differences for 1,3,5,7: {differences}.\n"
    return (
        "Predict wholesale log price change in seven calendar days.\n"
        f"{CROPS[row['item']]} month {issue_date.month} weekday {issue_date.isoweekday()} "
        f"price {number(row, PRICE, '.1f')} KRW/kg.\n"
        f"{difference_line}"
        f"Volume,market count,relative volume,breadth,mix,within market: {market}.\n"
        f"{weather_line}"
        "Predicted log price change:"
    )


def read_examples(include_differences=True, weather_subset=None):
    manifest = json.loads(DATA.with_name("manifest.json").read_text(encoding="utf-8"))
    if sha256(DATA) != manifest["sha256"]:
        raise ValueError("Price-difference dataset changed")
    weather = manifest["weather_columns"]
    assert len(weather) == 18 and manifest["new_columns"] == DIFFERENCES
    if weather_subset is not None:
        if not set(weather_subset).issubset(weather):
            raise ValueError("Unknown weather field")
        weather = weather_subset
    training, test = [], {}
    with gzip.open(DATA, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            current = date.fromisoformat(row[DATE])
            if current < ISSUE_START or current > ISSUE_END or not row["target_price"]:
                continue
            target = date.fromisoformat(row["target_date"])
            if target != current + timedelta(days=7):
                raise ValueError("Target must resolve exactly seven calendar days after issue")
            if current < CUTOFF <= target:
                continue
            actual = float(row["target_price"])
            origin = float(row[PRICE])
            assert actual > 0 and origin > 0 and all(math.isfinite(float(row[col])) for col in DIFFERENCES)
            assert all(math.isfinite(float(row[col])) for col in weather)
            example = {"item": row["item"], DATE: row[DATE], "resolved_at": row["target_date"],
                       "origin_price": origin, "actual_price": actual,
                       "prompt": prompt(row, current, weather, include_differences)}
            if target < CUTOFF:
                training.append(example)
            else:
                key = row["item"], row[DATE]
                if key in test:
                    raise ValueError(f"Duplicate test key {key}")
                test[key] = example
    ordered = []
    with LOCKED.open(encoding="utf-8-sig", newline="") as file:
        for reference in csv.DictReader(file):
            item = test.pop((reference["item"], reference[DATE]))
            assert item["resolved_at"] == reference["resolved_at"]
            assert math.isclose(item["actual_price"], float(reference["actual_price"]), abs_tol=1e-9, rel_tol=0)
            assert math.isclose(item["origin_price"], float(reference["origin_price"]), abs_tol=1e-9, rel_tol=0)
            ordered.append(item)
    assert not test and len(training) == 12048 and len(ordered) == 1099
    return training, ordered, weather, manifest["sha256"]


def encode(rows, tokenizer, device):
    batch = tokenizer(
        [row["prompt"] for row in rows], padding=True, pad_to_multiple_of=8,
        add_special_tokens=False, return_tensors="pt",
    )
    assert batch.input_ids.shape[1] <= 256
    return batch.input_ids.to(device), batch.attention_mask.to(device)


def score(model, head, tokens, mask):
    hidden = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    row_index = torch.arange(len(hidden), device=hidden.device)
    result = head(hidden[row_index, mask.sum(-1) - 1].float()).squeeze(-1)
    return result


def train_adapters(model, head, train_tokens, train_masks, labels, args):
    adapters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": adapters, "lr": 5e-5}, {"params": head.parameters(), "lr": 5e-4}],
        weight_decay=.01,
    )
    trace = []
    for epoch in range(args.epochs):
        started = time.monotonic()
        model.train()
        total_loss = 0.0
        order = torch.randperm(len(labels), device=labels.device)
        for step, chosen in enumerate(order.split(args.batch_size), start=1):
            optimizer.zero_grad(set_to_none=True)
            outputs = score(model, head, train_tokens[chosen], train_masks[chosen])
            loss = F.smooth_l1_loss(outputs, labels[chosen], beta=.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*adapters, *head.parameters()], 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(chosen)
            if step % 50 == 0:
                print(f"epoch {epoch + 1}: {step * args.batch_size} training rows", flush=True)
        record = {"epoch": epoch + 1, "train_loss": total_loss / len(labels),
                  "updates": step, "seconds": round(time.monotonic() - started, 2)}
        trace.append(record)
        print(record, flush=True)
    assert any(parameter.detach().abs().max().item() > 0 for name, parameter in model.named_parameters()
               if name.endswith(".up"))
    return trace


def evaluate(test, estimates):
    predictions = []
    for row, estimate in zip(test, estimates, strict=True):
        prediction = row["origin_price"] * math.exp(estimate)
        assert math.isfinite(prediction) and prediction > 0
        predictions.append({key: value for key, value in row.items() if key != "prompt"} | {"qwen": prediction})
    metrics = {}
    for item in ["전체", *CROPS]:
        subset = [row for row in predictions if item == "전체" or row["item"] == item]
        errors = [row["qwen"] - row["actual_price"] for row in subset]
        baseline = [row["origin_price"] - row["actual_price"] for row in subset]
        metrics[item] = {"rows": len(errors), "mae": statistics.fmean(map(abs, errors)),
                         "rmse": math.sqrt(statistics.fmean(error ** 2 for error in errors)),
                         "persistence_mae": statistics.fmean(map(abs, baseline))}
    return predictions, metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=48)
    cli.add_argument("--no-added-diffs", action="store_true",
                     help="Remove the four price difference values from the prompt while keeping the same cohort")
    cli.add_argument("--weather-fields", nargs="*", default=None)
    args = cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The configured Qwen adapter run requires CUDA")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    device = torch.device("cuda")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    train, test, weather, dataset_hash = read_examples(include_differences=not args.no_added_diffs, weather_subset=args.weather_fields)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="right")
    train_ids, train_mask = encode(train, tokenizer, device)
    test_ids, test_mask = encode(test, tokenizer, device)
    returns = [math.log(row["actual_price"] / row["origin_price"]) for row in train]
    scale = statistics.pstdev(returns)
    labels = torch.tensor(returns, device=device, dtype=torch.float32) / scale
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    adapters = attach_adapters(torch, model, rank=8, layers=2)
    assert len(adapters) == 4
    head = torch.nn.Linear(model.config.hidden_size, 1, device=device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    print(f"{len(train)} train, {len(test)} test, {train_ids.shape[1]} padded training tokens", flush=True)
    trace = train_adapters(model, head, train_ids, train_mask, labels, args)
    model.eval()
    estimates = []
    with torch.inference_mode():
        for start in range(0, len(test), args.batch_size):
            stop = start + args.batch_size
            estimates.extend((score(model, head, test_ids[start:stop], test_mask[start:stop]) * scale).tolist())
    predictions, metrics = evaluate(test, estimates)
    with (args.out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    torch.save({"adapters": {name: param.detach().cpu() for name, param in model.named_parameters()
                            if param.requires_grad},
                "head": {name: param.detach().cpu() for name, param in head.state_dict().items()},
                "log_return_scale": scale}, args.out / "adapter_and_regression_head.pt")
    result = {
        "model": model.config._name_or_path, "model_snapshot": args.model.name,
        "model_variant": "Qwen2.5-0.5B-Instruct final two q/v attention LoRA adapters and continuous linear head",
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__, "qwen_dtype": "bfloat16",
        "target": "log of observed price ratio exactly seven calendar days after the issue date",
        "scope": "one model for all four crops",
        "training_rows": len(train), "test_rows": len(test),
        "train_first_origin": min(row[DATE] for row in train),
        "last_train_target": max(row["resolved_at"] for row in train),
        "test_first_origin": min(row[DATE] for row in test),
        "test_last_origin": max(row[DATE] for row in test),
        "difference_inputs": [] if args.no_added_diffs else DIFFERENCES,
        "market_inputs": [PRICE, *MARKET], "weather_inputs": weather,
        "calendar_inputs": ["crop", "month", "weekday"],
        "difference_encoding": None if args.no_added_diffs else "explicit signed numeric text, rounded to 0.1 KRW/kg",
        "weather_encoding": "weather inputs in declared order, rounded to three significant figures",
        "epochs_preassigned": args.epochs, "validation_or_test_used_for_fit": False,
        "training_loss": "smooth L1 on log returns divided by the training standard deviation",
        "lora_rank": 8, "adapter_lr": 5e-5, "head_lr": 5e-4, "batch_size": args.batch_size,
        "seed": SEED, "dataset_sha256": dataset_hash, "cohort_sha256": sha256(LOCKED),
        "training_trace": trace, "seconds": round(time.monotonic() - started, 2), "metrics": metrics,
    }
    (args.out / "protocol.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
