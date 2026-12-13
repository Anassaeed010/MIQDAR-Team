"""E0: هل الحاسبة تعيد أرقام مثال الفصل الأول بالضبط؟ ثم السلسلة كاملة على مثال الحجز.

التشغيل (من مجلد المشروع):  python runs/E0_chain.py
المخرجات: runs/out/E0/  (results.json + summary.md + chain.csv)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miqdar import (size_functions, constant_rate, power_law,
                    estimate_cost, estimate_duration)

OUT = ROOT / "runs" / "out" / "E0"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- الجزء أ: إعادة مثال الفصل الأول ----------
CH1 = {"hours": 360, "rate": 120, "overhead": 0.10, "capacity": 50, "buffer": 2}
EXPECTED = {"cost": 47_520, "min_weeks": 7.2}

cost = estimate_cost(CH1["hours"], CH1["rate"], CH1["overhead"])
dur = estimate_duration(CH1["hours"], CH1["capacity"], CH1["buffer"])
check = {
    "cost": round(cost.value, 2), "expected_cost": EXPECTED["cost"],
    "cost_ok": abs(cost.value - EXPECTED["cost"]) < 1e-6,
    "min_weeks": round(dur.value["min_weeks"], 4), "expected_min_weeks": EXPECTED["min_weeks"],
    "weeks_ok": abs(dur.value["min_weeks"] - EXPECTED["min_weeks"]) < 1e-9,
    "weeks_with_buffer": dur.value["weeks_with_buffer"],
}

# ---------- الجزء ب: السلسلة كاملة على مثال الحجز ----------
example = json.loads((ROOT / "data" / "examples" / "booking_app.json").read_text(encoding="utf-8"))
EFFORT_MODELS = {
    "rate_5h": lambda u: constant_rate(u, 5),
    "power_appA": lambda u: power_law(u, 25.79, 0.786, "الملحق A (أُعيد بناؤه، 10 ديسمبر)"),
}
rows, traces = [], {}
for method in ["ifpug", "nesma_estimated", "nesma_indicative"]:
    size = size_functions(example["functions"], method)
    for mname, model in EFFORT_MODELS.items():
        eff = model(size.value)
        c = estimate_cost(eff.value, CH1["rate"], CH1["overhead"])
        d = estimate_duration(eff.value, CH1["capacity"], CH1["buffer"])
        key = f"{method}|{mname}"
        rows.append({
            "sizing": method, "effort_model": mname, "ufp": size.value,
            "hours": round(eff.value, 1), "cost_sar": round(c.value),
            "min_weeks": round(d.value["min_weeks"], 1),
            "weeks_with_buffer": round(d.value["weeks_with_buffer"], 1),
            "assumed_steps": sum(s.assumption for r in (size, eff, c, d) for s in r.steps),
        })
        traces[key] = {"sizing": size.to_dict(), "effort": eff.to_dict(),
                       "cost": c.to_dict(), "duration": d.to_dict()}

# ---------- الحفظ ----------
(OUT / "results.json").write_text(json.dumps({"ch1_check": check, "chain": rows,
    "traces": traces}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
with open(OUT / "chain.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

size_est = size_functions(example["functions"], "nesma_estimated")
lines = ["# E0 — نتائج", "",
         "## أ. مثال الفصل الأول",
         f"- التكلفة: {check['cost']:,.0f} (المتوقع {check['expected_cost']:,}) → {'✔' if check['cost_ok'] else '✘'}",
         f"- المدة الدنيا: {check['min_weeks']} أسبوع (المتوقع {check['expected_min_weeks']}) → {'✔' if check['weeks_ok'] else '✘'}",
         f"- مع الهامش: {check['weeks_with_buffer']} أسبوع", "",
         "## ب. السلسلة على مثال الحجز", "",
         "| العدّ | نموذج الجهد | UFP | ساعات | تكلفة (ريال) | أسابيع دنيا | مع الهامش | خطوات مفترضة |",
         "|---|---|---|---|---|---|---|---|"]
lines += [f"| {r['sizing']} | {r['effort_model']} | {r['ufp']} | {r['hours']:,} | {r['cost_sar']:,} | "
          f"{r['min_weeks']} | {r['weeks_with_buffer']} | {r['assumed_steps']} |" for r in rows]
lines += ["", "## ج. السياسات (NESMA التقديري)",
          f"- مستبعد: {size_est.details['excluded']}",
          f"- محال لطبقة التعديل: {size_est.details['to_adjustment']}",
          f"- معلّق غير محتسب: {size_est.details['unresolved']}",
          f"- تحذيرات: {size_est.warnings}"]
(OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sys.exit(0 if check["cost_ok"] and check["weeks_ok"] else 1)
