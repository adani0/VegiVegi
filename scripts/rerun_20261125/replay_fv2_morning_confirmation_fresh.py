"""Replay locked alarm-confirmation models with two separately initialized voter groups."""

import argparse
from itertools import product
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_fv2_guarded_alert_history import IDENTITY, RAW_MODEL, STRICT_MODEL, write_table
from evaluate_fv2_morning_alert_confirmation import (
    OUT as SOURCE, ROOT, KEYS, CONTEXT, FEATURES, LEARNERS, NO_OP,
    assemble, describe, input_panel, ledger, old_calendars, probabilities, same_116, train,
)
from replicate_fv2_np_chronology_seed_panel import OUT as PANEL, STAGES, read_scores, score_fields
from select_fv2_sixteen_voter_guard import annual_ledgers, fixed_prior, fixed_test, quarter_ledgers, voter_ledgers


OUT = ROOT / "model_results/fv2_morning_20261210/alert_confirmation/fresh_voters"
GROUPS = {"fresh_1": STAGES[2][:16], "fresh_2": STAGES[2][16:32]}


def extract(year, seeds, expected):
    frames = []
    for seed in seeds:
        path = PANEL / f"seed_{seed}" / f"scores_{year}.csv.gz"
        score = score_fields(read_scores(path).sort_values(KEYS, ignore_index=True))
        pd.testing.assert_frame_equal(score[IDENTITY], expected[IDENTITY], check_dtype=False)
        frames.append(score)
    return {
        RAW_MODEL: np.column_stack([frame.mean3 for frame in frames]),
        STRICT_MODEL: np.column_stack([frame.baseline for frame in frames]),
    }


def parsed_rule(value):
    tag, scope, margin, risk = value.split("__")
    return NO_OP if tag == "none" else (tag, scope, float(margin.removeprefix("margin")), float(risk.removeprefix("risk")))


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    source_lock = SOURCE / "selection_before_2026.json"
    locked = json.loads(source_lock.read_text(encoding="utf-8"))["selected"]
    rules = {role: parsed_rule(value) for role, value in locked.items()}
    prior, _ = fixed_prior(STAGES[0])
    if args.preflight:
        archived = extract(2025, STAGES[0], prior)
        assert (archived[RAW_MODEL].shape, archived[STRICT_MODEL].shape) == ((1191, 16), (1191, 16))
        selections = quarter_ledgers(prior, archived)
        assert sum(len(c[RAW_MODEL]) for c in selections.values()) == 899
        print("Passed identity, 16-voter archive, and 2025 quarter checks. Test scores were not opened.", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    available = {name: seeds for name, seeds in GROUPS.items()
                 if all((PANEL / f"seed_{seed}/complete.json").is_file() for seed in seeds)}
    plan = dict(
        groups=GROUPS, available_groups=available, fixed_candidate_ids=locked,
        selection_checksum=sha256(source_lock.read_bytes()).hexdigest(),
        risk_models="Identical training recipe, fitted on original voters and pre-2025 confirmed outcomes",
        rule="New voter group probabilities may change; all existing risk model parameters, margin and risk thresholds fixed",
    )
    (OUT / "protocol_before_test.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if not available:
        print("No complete fixed fresh group; no evaluation performed.", flush=True)
        return
    panel, _, _ = input_panel()
    features = panel[KEYS + CONTEXT]
    historical = old_calendars()
    known = pd.concat([assemble(annual_ledgers(historical, year), features) for year in range(2018, 2025)], ignore_index=True)
    heads = {pair: train(known, *pair, 2025) for pair in product(LEARNERS, FEATURES)}
    rows = []
    held = None
    for name, seeds in available.items():
        validation_scores = extract(2025, seeds, prior)
        val_blocks = [assemble(block, features) for block in quarter_ledgers(prior, validation_scores).values()]
        val = pd.concat(val_blocks, ignore_index=True).sort_values(KEYS, ignore_index=True)
        assert (len(val), int(val.spike_label.sum())) == (899, 124)
        if held is None:
            held, _ = fixed_test(STAGES[0])
        test_scores = extract(2026, seeds, held)
        test = assemble(voter_ledgers((prior, validation_scores), (held, test_scores)), features)
        for year, assessment in ((2025, val), (2026, test)):
            scores = probabilities(assessment, heads)
            for role, rule in rules.items():
                applied = ledger(assessment, scores, rule)
                rows.append(dict(group=name, year=year, role=role, policy="cutoff", **describe(applied, 16)))
                if year == 2026:
                    rows.append(dict(group=name, year=year, role=role, policy="same_116", **same_116(applied)))
                    write_table(applied, OUT / f"test_{name}_{role}.csv.gz")
    result = pd.DataFrame(rows)
    write_table(result, OUT / "metrics.csv")
    print(result[["group", "year", "role", "policy", "tp", "fp", "detected", "lost_tp"]].to_string(index=False))


if __name__ == "__main__":
    main()
