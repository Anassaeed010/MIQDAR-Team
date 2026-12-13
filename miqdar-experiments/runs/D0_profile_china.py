"""D0: فحص بيانات China قبل أي نموذج.

الأسئلة:
1. هل الملف هو نفس النسخة المنشورة؟ (بصمة MD5)
2. كم مشروعًا، وما الأعمدة؟
3. أي الأعمدة لا تُعرف قبل بدء المشروع؟ (خطر التسرّب)
4. كم مشروعًا صغيرًا عندنا؟ (جمهور مقدار)
5. هل الحجم المسجّل AFP، وهل يساوي مجموع المكونات الخمسة؟

التشغيل:  python runs/D0_profile_china.py
المدخل:   data/raw/china.arff  (من https://zenodo.org/record/268446 ، رخصة CC BY 4.0)
المخرجات: runs/out/D0/
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "china.arff"
OUT = ROOT / "runs" / "out" / "D0"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_MD5 = "e3782d76345c9fd863efa3eafedf7f3e"

# أعمدة تُعرف فقط بعد انتهاء المشروع أو مشتقة من الجهد نفسه → ممنوعة كمدخلات
LEAKY_HINTS = ["effort", "pdr", "npdr", "npdu", "duration"]

if not RAW.exists():
    sys.exit(f"الملف غير موجود: {RAW}\nحمّله من https://zenodo.org/record/268446")

md5 = hashlib.md5(RAW.read_bytes()).hexdigest()
data, meta = arff.loadarff(RAW)
df = pd.DataFrame(data)
for c in df.columns:  # النصوص في ARFF تُقرأ bytes
    if df[c].dtype == object:
        df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)

cols = list(df.columns)
lower = {c: c.lower() for c in cols}
target = next((c for c in cols if lower[c] == "effort"), None)
leaky = [c for c in cols if c != target and any(h in lower[c] for h in LEAKY_HINTS)]
size_col = next((c for c in cols if lower[c] == "afp"), None)
parts = [c for c in cols if lower[c] in {"input", "output", "enquiry", "file", "interface"}]

report = {
    "md5": md5, "md5_matches_published": md5 == EXPECTED_MD5,
    "rows": len(df), "columns": cols, "target": target,
    "leaky_columns_excluded_from_inputs": leaky,
    "allowed_input_columns": [c for c in cols if c not in leaky and c != target
                              and lower[c] != "id"],
}

if target:
    y = df[target].astype(float)
    report["effort_hours"] = {
        "min": y.min(), "median": y.median(), "mean": round(y.mean(), 1), "max": y.max(),
        "skew": round(float(y.skew()), 2), "skew_of_log": round(float(np.log(y).skew()), 2),
    }

if size_col:
    s = df[size_col].astype(float)
    report["size_afp"] = {"min": s.min(), "median": s.median(), "mean": round(s.mean(), 1),
                          "max": s.max()}
    report["small_projects"] = {f"<= {k}": int((s <= k).sum()) for k in (100, 200, 300, 500)}
    if parts:
        ufp_from_parts = df[parts].astype(float).sum(axis=1)
        report["afp_equals_sum_of_5_parts"] = {
            "parts": parts,
            "share_exact": round(float((ufp_from_parts == s).mean()), 3),
            "median_ratio_afp_to_parts": round(float((s / ufp_from_parts.replace(0, np.nan)).median()), 3),
        }
    if target:
        hpp = y / s
        report["hours_per_point"] = {"median": round(float(hpp.median()), 2),
                                     "p10": round(float(hpp.quantile(.1)), 2),
                                     "p90": round(float(hpp.quantile(.9)), 2)}
        # المعادلة الأسية بانحدار على اللوغاريتم: log(y) = log(a) + b·log(s)
        b, loga = np.polyfit(np.log(s), np.log(y), 1)
        report["power_law_fit_all_data"] = {"a": round(float(np.exp(loga)), 3), "b": round(float(b), 3)}

(OUT / "profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                  encoding="utf-8")
df.describe().T.to_csv(OUT / "describe.csv", encoding="utf-8-sig")
print(json.dumps(report, ensure_ascii=False, indent=2, default=float))
