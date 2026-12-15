"""Appendix H: Project SANAD, 190 UFP. Run: python sanad_case_study.py"""
import json
from pathlib import Path

A, B = 25.8347006787376, 0.7856285157693862  # fitted on the China training split (Section 2.7)
GROUPS = {"ILF": (7, 61), "EIF": (2, 12), "EI": (21, 69), "EO": (5, 24), "EQ": (7, 24)}  # Table H.1
RATE, EXPENSES, HOURS_PER_WEEK = 120, 0.10, 48
ACTUAL = {"8 h per day": 144, "10 h per day": 180, "12 h per day": 216}  # Table H.3

components = sum(n for n, _ in GROUPS.values())
ufp = sum(p for _, p in GROUPS.values())
assert (components, ufp) == (42, 190)
out = {"components": components, "ufp": ufp, "methods": {}}
for name, hours in (("fixed_rate_5h", ufp * 5), ("log_linear", A * ufp ** B)):
    out["methods"][name] = {
        "hours": round(hours, 2),
        "cost_sar": round(hours * RATE * (1 + EXPENSES), 2),
        "weeks_one_developer": round(hours / HOURS_PER_WEEK, 1),
        "overestimate": {k: round(hours / v, 1) for k, v in ACTUAL.items()},
    }
Path(__file__).with_name("sanad_results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
