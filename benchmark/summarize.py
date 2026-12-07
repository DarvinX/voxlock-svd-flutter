"""Recompute the call timing summaries from the published run-level CSV."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

groups = defaultdict(list)
with Path(__file__).with_name("runs.csv").open(newline="") as src:
    for row in csv.DictReader(src):
        groups[(row["student"], row["variant"], int(row["packet_ms"]))].append(row)

print("student,variant,packet_ms,p95_median_ms,rtf_median,missed,timed")
for key, rows in sorted(groups.items()):
    assert len(rows) == 3
    def total(field):
        return sum(int(row[field]) for row in rows)

    def middle(field):
        return median(float(row[field]) for row in rows)

    print(*key, f"{middle('p95_ms'):.3f}", f"{middle('rtf'):.3f}",
          total("call_deadline_misses"), total("packets_timed"), sep=",")
