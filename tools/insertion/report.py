"""Print one line per case from results.json files: report.py results.json ..."""

import json
import sys

FIELDS = ("found_mean", "used_mean", "fallback_pct", "residual_over_1e5_pct", "worst_residual", "iterations_mean",
          "step_ms_median", "penetration_max_um", "drift_median_mm", "drift_max_mm", "turn_max_mrad",
          "inserted_worlds", "remaining_max_mm")
print("case," + ",".join(FIELDS) + ",simulated_s,failure")
for path in sys.argv[1:]:
    for r in json.load(open(path)):
        name = f"{r['part']}-{r['phase']} " + (
            r.get("case") or f"cap={r['cap']} penalty={r['penalty']} tol={r['tolerance']}")
        print(",".join([name] + [f"{r[f]:.4g}" if f in r else "" for f in FIELDS]
                       + [f"{r.get('simulated_s', 0):.3f}", r["failure"][-160:].replace("\n", " ")]))
