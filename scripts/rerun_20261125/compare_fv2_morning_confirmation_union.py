"""Compare the union of two individually locked false-alert rules on the shared cohort."""

from hashlib import sha256
import json

import pandas as pd

from evaluate_fv2_guarded_alert_history import IDENTITY, KEYS, SEEDS, describe, write_table
from evaluate_fv2_morning_alert_confirmation import OUT as CONFIRM, budget, select
from select_fv2_sixteen_voter_guard import OUT as VOTERS


OUT = CONFIRM / "combined_with_voters"


def load(path):
    return pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip").sort_values(KEYS, ignore_index=True)


def lock_comparison():
    vote_path = VOTERS / "selection_before_2026.json"
    confirm_path = CONFIRM / "selection_before_2026.json"
    vote = json.loads(vote_path.read_text(encoding="utf-8"))["settings"]
    confirm = json.loads(confirm_path.read_text(encoding="utf-8"))["selected"]
    assert vote["eligible_improving"] > 0
    stats = pd.read_csv(CONFIRM / "historical_and_2025_screen.csv")
    assert confirm["exact_retention"] == select(stats, True)
    assert confirm["allow_one"] == select(stats, False)
    plan = dict(
        vote=vote["rule"],
        confirmation=confirm,
        vote_lock=sha256(vote_path.read_bytes()).hexdigest(),
        confirmation_lock=sha256(confirm_path.read_bytes()).hexdigest(),
        strict_rule="Veto when either constituent rejects. Both selected independently with no lost historical true dates.",
        slack_rule="Veto when either rejects. Confirmation is allowed one lost true date across 2022–24 and one in 2025.",
        selection="No additional settings estimated or ranked using 2026; both combinations replayed.",
    )
    path = OUT / "comparison_plan.json"
    if path.is_file():
        assert json.loads(path.read_text(encoding="utf-8")) == plan
    else:
        path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    lock_comparison()
    prior_rule = load(VOTERS / "selected_alerts_2026.csv.gz")
    baseline = load(CONFIRM / "test_baseline.csv.gz")
    exact = load(CONFIRM / "test_exact_retention.csv.gz")
    slack = load(CONFIRM / "test_allow_one.csv.gz")
    assert (len(baseline), int(baseline.spike_label.sum())) == (1099, 126)
    for frame in (prior_rule, exact, slack):
        pd.testing.assert_frame_equal(frame[IDENTITY + ["baseline"]], baseline[IDENTITY + ["baseline"]])
        assert (frame.alert <= baseline.baseline).all()
    veto = baseline.baseline & ~prior_rule.alert
    zero = baseline.baseline & ~baseline.alert
    tests = {
        "baseline": zero, "existing_voter": veto, "confirmation_exact": exact.veto,
        "confirmation_slack": slack.veto, "union_exact": veto | exact.veto, "union_slack": veto | slack.veto,
    }
    rows = []
    baseline_116 = budget(baseline, 29)
    for method, discard in tests.items():
        operation = baseline.assign(alert=baseline.baseline & ~discard)
        matching = budget(baseline.assign(score=baseline.score.mask(discard, -1.0)), 29)
        assert int(matching.sum()) == int(baseline_116.sum()) == 116
        rows.append(dict(method=method, policy="prior_year_cutoff", **describe(operation, len(SEEDS))))
        rows.append(dict(method=method, policy="same_116", **describe(
            baseline.assign(baseline=baseline_116, alert=matching), len(SEEDS),
        )))
        if method.startswith("union"):
            write_table(operation, OUT / f"test_{method}.csv.gz")
    combined = pd.DataFrame(rows)
    write_table(combined, OUT / "test_metrics.csv")
    overlap = baseline.loc[baseline.baseline, IDENTITY].assign(
        voter_veto=veto, confirmation_exact=exact.veto, confirmation_slack=slack.veto,
    )
    write_table(overlap, OUT / "test_veto_overlap.csv")
    print(combined[["method", "policy", "tp", "fp", "f1", "detected", "lost_tp",
                    "exact_true_dates", "exact_incident_first_dates"]].to_string(index=False))


if __name__ == "__main__":
    main()
