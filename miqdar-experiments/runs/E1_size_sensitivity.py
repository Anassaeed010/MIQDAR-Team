"""E1: هل يتغير التقدير عندما يتغير الحجم؟

ملاحظة الدكتور: GB أعطى نفس التقدير (1,432.34 ساعة) لـ74 و90 نقطة.
فرضية أنس: السبب طريقة تعامل النموذج مع الجهد.
نختبرها بمقارنة نفس النموذج على الجهد الخام وعلى لوغاريتم الجهد.

التصميم:
- تدريب على 80% من المشاريع (بذرة ثابتة)، المدخل الوحيد UFP لعزل أثر الحجم.
- مسح الحجم من 50 إلى 300 بخطوة 1 (251 قيمة)، وقياس:
    * عدد التقديرات المختلفة (كلما قلّ = درجات أعرض)
    * هل 74 و90 يعطيان نفس الرقم؟
    * هل التقدير ينقص أحيانًا مع زيادة الحجم؟ (يخالف المنطق)
- ثم نفس الشيء بكل المدخلات المسموحة (المدخلات الأخرى ثابتة عند وسيطها).

التشغيل:  python runs/E1_size_sensitivity.py
المخرجات: runs/out/E1/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_china, allowed_inputs, TARGET, SEED

OUT = Path(__file__).resolve().parent / "out" / "E1"
OUT.mkdir(parents=True, exist_ok=True)

df = load_china()
df["UFP"] = df[["Input","Output","Enquiry","File","Interface"]].sum(axis=1)
df = df.drop(columns=["AFP"])
train, test = train_test_split(df, test_size=0.2, random_state=SEED)
SWEEP = np.arange(50, 301)


class Model:
    """غلاف موحد: fit على X وy، و predict يرجع ساعات دائمًا."""
    def __init__(self, est, log_target):
        self.est, self.log = est, log_target

    def fit(self, X, y):
        self.est.fit(X, np.log(y) if self.log else y)
        return self

    def predict(self, X):
        p = self.est.predict(X)
        return np.exp(p) if self.log else p


def power_law():
    class PL:
        def fit(self, X, y):
            self.b, self.loga = np.polyfit(np.log(X.iloc[:, 0]), np.log(y), 1)
            return self
        def predict(self, X):
            return np.exp(self.loga) * X.iloc[:, 0].to_numpy() ** self.b
    return PL()


def models(n_features, afp_index):
    mono = [0] * n_features
    mono[afp_index] = 1  # التقدير لا ينقص إذا زاد الحجم
    return {
        "GB — جهد خام": Model(GradientBoostingRegressor(random_state=SEED), False),
        "GB — لوغاريتم الجهد": Model(GradientBoostingRegressor(random_state=SEED), True),
        "HistGB مقيّد — لوغاريتم": Model(HistGradientBoostingRegressor(
            random_state=SEED, monotonic_cst=mono), True),
    }


def sweep_frame(cols):
    base = train[cols].median()
    X = pd.DataFrame([base] * len(SWEEP)).reset_index(drop=True)
    X["UFP"] = SWEEP
    return X[cols]


def analyse(name, pred):
    p74, p90 = pred[SWEEP == 74][0], pred[SWEEP == 90][0]
    drops = int((np.diff(pred) < -1e-9).sum())
    return {"model": name, "distinct_values_50_300": int(len(np.unique(np.round(pred, 6)))),
            "pred_74": round(float(p74), 1), "pred_90": round(float(p90), 1),
            "same_74_90": bool(abs(p74 - p90) < 1e-6),
            "change_74_to_90_pct": round(float((p90 / p74 - 1) * 100), 1),
            "decreases_when_size_grows": drops}


results, curves = {}, {}
for setup, cols in [("size_only", ["UFP"]), ("all_allowed", allowed_inputs(df))]:
    rows = []
    Xs = sweep_frame(cols)
    for name, m in models(len(cols), cols.index("UFP")).items():
        m.fit(train[cols], train[TARGET])
        pred = m.predict(Xs)
        rows.append(analyse(name, pred))
        curves[(setup, name)] = pred
    if setup == "size_only":
        pl = power_law().fit(train[["UFP"]], train[TARGET])
        pred = pl.predict(Xs)
        rows.append(analyse("معادلة أسية (log-log)", pred) | {"a": round(float(np.exp(pl.loga)), 2),
                                                             "b": round(float(pl.b), 3)})
        curves[(setup, "معادلة أسية (log-log)")] = pred
    results[setup] = rows

# كم مشروع تدريب في المنطقة 50–300 وحول 74–90؟
coverage = {"train_projects": len(train),
            "train_50_300": int(train["UFP"].between(50, 300).sum()),
            "train_70_95": int(train["UFP"].between(70, 95).sum())}

(OUT / "results.json").write_text(json.dumps({"coverage": coverage, "results": results},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame([r | {"setup": s} for s, rs in results.items() for r in rs]).to_csv(
    OUT / "summary.csv", index=False, encoding="utf-8-sig")

# رسم: منحنى التقدير مقابل الحجم (المدخل الوحيد UFP)
fig, ax = plt.subplots(figsize=(9, 5))
labels = {"GB — جهد خام": "GB raw effort", "GB — لوغاريتم الجهد": "GB log effort",
          "HistGB مقيّد — لوغاريتم": "HistGB monotonic (log)",
          "معادلة أسية (log-log)": "Power law (log-log)"}
for (setup, name), pred in curves.items():
    if setup == "size_only":
        ax.plot(SWEEP, pred, label=labels[name], drawstyle="steps-post" if "GB" in name else "default")
ax.axvline(74, ls=":", c="grey"); ax.axvline(90, ls=":", c="grey")
ax.set_xlabel("Size (UFP)"); ax.set_ylabel("Predicted effort (person-hours)")
ax.set_title("E1: predicted effort vs size, trained on China (80%), size as only input")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "E1_curves.png", dpi=130)

print(json.dumps({"coverage": coverage, "results": results}, ensure_ascii=False, indent=2))
