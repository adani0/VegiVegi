"""Index completed fv2 experiments and hash the inputs to their comparison tables."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/"model_results"
OUT=RESULT/"fv2_midnight_report"


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def table_size(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        header=next(reader,[])
        return max(0,sum(1 for row in reader if len(row)==len(header)))


def archive_index(audit):
    groups=Counter(audit.study)
    milestones=[]
    for folder in sorted(RESULT.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(("fv2_next_","fv2_midnight_")) or folder==OUT:
            continue
        potential=("screen_2025.csv","screen_2023_2024.csv","historical_screen.csv","validation_2025.csv",
                   "validation_selection.csv","screen_2023_2025.csv","historical_selection.csv",
                   "stability_summary.csv","replication_summary.csv","annual_metrics.csv","selection_2025.json")
        checked={p.name:p for p in folder.iterdir() if p.is_file()}
        tables=[(name,table_size(checked[name])) for name in potential if name in checked and name.endswith(".csv")]
        anchors=[p.name for p in folder.glob("*protocol*.json")]
        if tables or anchors:
            milestones.append(dict(
                experiment=folder.name,
                matched_2026_score_streams=groups[folder.name],
                available_evidence=" | ".join(f"{name} ({n} data rows)" for name,n in tables),
                protocol_records=" | ".join(sorted(anchors)),
                path=folder.relative_to(ROOT).as_posix(),
            ))
    return milestones


def gather():
    OUT.mkdir(exist_ok=True)
    audit=pd.read_csv(OUT/"cohort_audit.csv")
    assert (audit.n==1099).all() and audit.matching_keys_labels_episode_ids.all()
    rows=archive_index(audit)
    pd.DataFrame(rows).to_csv(OUT/"experiment_index.csv",index=False,encoding="utf-8-sig")
    scorefile_manifest=[]
    for relative, group in audit.groupby("score_source",sort=True):
        path=ROOT/relative
        scorefile_manifest.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,
                                       groups=len(group),sha256=sha(path)))
    pd.DataFrame(scorefile_manifest).to_csv(OUT/"score_file_manifest.csv",index=False,encoding="utf-8-sig")
    counts={"checked_at_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "verified_score_streams":len(audit),"distinct_score_files":len(scorefile_manifest),
            "report_experiments":len(rows)}
    long=RESULT/"fv2_midnight_extended_search"
    for name,label in [("historical_screen.csv","historical_candidates"),
                       ("validation_2025.csv","2025_refinements"),("test_metrics.csv","2026_test_metric_rows")]:
        p=long/name
        try:
            counts[label]=table_size(p)
        except OSError:
            counts[label]=0
    (OUT/"verification_snapshot.json").write_text(json.dumps(counts,indent=2),encoding="utf-8")
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    gather()

