"""E2: هل النماذج دقيقة على مشاريع لم ترها؟

السؤال: أي نموذج تقديراته أقرب للجهد الفعلي، وهل يتفوق على خط الأساس (الوسيط)؟
ملاحظة الدكتور: النموذج المختار كان أسوأ من الوسيط على بيانات China.

التصميم:
1. نفس تقسيم E1: 80% تدريب و20% اختبار (100 مشروع لم يرها أي نموذج).
2. للتأكد أن النتيجة ليست حظ تقسيمة واحدة: تحقق متقاطع 5 أجزاء × 10 تكرارات (50 تقسيمة).
3. نفس القياس على المشاريع الصغيرة (≤ 300 نقطة)، لأنها جمهور مقدار.

المقاييس (الساعات):
- MAE: متوسط |الفعلي − التقدير|
- MdAE: وسيط |الفعلي − التقدير| (لا يتأثر بمشروع شاذ)
- PRED(25): نسبة المشاريع التي خطؤها أقل من 25% من الفعلي
- SA: كم النموذج أفضل من التخمين العشوائي (Shepperd & MacDonell 2012). 0 = لا فائدة.

التشغيل:  python runs/E2_accuracy.py
المخرجات: runs/out/E2/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, RepeatedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_china, allowed_inputs, TARGET, SEED

OUT = Path(__file__).resolve().parent / "out" / "E2"
OUT.mkdir(parents=True, exist_ok=True)
df = load_china()
df["UFP"] = df[["Input","Output","Enquiry","File","Interface"]].sum(axis=1)
df = df.drop(columns=["AFP"])
ALL = allowed_inputs(df)
SMALL = 300


# ---------- النماذج: كل واحد fit(train) ثم predict(X) يرجع ساعات ----------
class Median:
    def fit(self, tr): self.m = tr[TARGET].median(); return self
    def predict(self, X): return np.full(len(X), self.m)


class ConstantRate:
    def fit(self, tr): self.r = (tr[TARGET] / tr["UFP"]).median(); return self
    def predict(self, X): return X["UFP"].to_numpy() * self.r


class PowerLaw:
    def fit(self, tr):
        self.b, self.loga = np.polyfit(np.log(tr["UFP"]), np.log(tr[TARGET]), 1); return self
    def predict(self, X): return np.exp(self.loga) * X["UFP"].to_numpy() ** self.b


class Tree:
    def __init__(self, make, cols, log):
        self.make, self.cols, self.log = make, cols, log
    def fit(self, tr):
        y = np.log(tr[TARGET]) if self.log else tr[TARGET]
        self.est = self.make(self.cols).fit(tr[self.cols], y); return self
    def predict(self, X):
        p = self.est.predict(X[self.cols]); return np.exp(p) if self.log else p


def gb(cols): return GradientBoostingRegressor(random_state=SEED)
def hgb_mono(cols):
    return HistGradientBoostingRegressor(random_state=SEED,
                                         monotonic_cst=[1 if c == "UFP" else 0 for c in cols])


MODELS = {
    "الوسيط (خط الأساس)": lambda: Median(),
    "المعدل الثابت (وسيط س/نقطة)": lambda: ConstantRate(),
    "المعادلة الأسية": lambda: PowerLaw(),
    "GB خام — حجم فقط": lambda: Tree(gb, ["UFP"], False),
    "GB خام — كل المدخلات": lambda: Tree(gb, ALL, False),
    "GB لوغاريتم — كل المدخلات": lambda: Tree(gb, ALL, True),
    "HistGB مقيّد — كل المدخلات": lambda: Tree(hgb_mono, ALL, True),
}


# ---------- المقاييس ----------
def random_guess_mae(y_true, y_train, rng, runs=1000):
    """التخمين العشوائي: لكل مشروع نأخذ جهد مشروع تدريب عشوائي."""
    guesses = rng.choice(y_train, size=(runs, len(y_true)))
    return np.abs(guesses - y_true).mean()


def metrics(y, p, mae_rand):
    err = np.abs(y - p)
    mae = err.mean()
    return {"MAE": mae, "MdAE": float(np.median(err)),
            "PRED25": float((err / y <= 0.25).mean() * 100),
            "SA": float((1 - mae / mae_rand) * 100)}


def evaluate(tr, te, rng):
    rows = {}
    for name, make in MODELS.items():
        p = make().fit(tr).predict(te)
        y = te[TARGET].to_numpy()
        small = te["UFP"].to_numpy() <= SMALL
        rows[name] = {
            "all": metrics(y, p, random_guess_mae(y, tr[TARGET].to_numpy(), rng)),
            "small": metrics(y[small], p[small],
                             random_guess_mae(y[small], tr[TARGET].to_numpy(), rng)),
        }
    return rows


rng = np.random.default_rng(SEED)

# 1) نفس تقسيم E1
tr, te = train_test_split(df, test_size=0.2, random_state=SEED)
holdout = evaluate(tr, te, rng)

# 2) 50 تقسيمة
runs = []
for tr_i, te_i in RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(df):
    runs.append(evaluate(df.iloc[tr_i], df.iloc[te_i], rng))

cv = {}
for name in MODELS:
    cv[name] = {}
    for part in ("all", "small"):
        mae = np.array([r[name][part]["MAE"] for r in runs])
        mdae = np.array([r[name][part]["MdAE"] for r in runs])
        sa = np.array([r[name][part]["SA"] for r in runs])
        base = np.array([r["الوسيط (خط الأساس)"][part]["MdAE"] for r in runs])
        cv[name][part] = {"MAE_mean": mae.mean(), "MAE_sd": mae.std(),
                          "MdAE_mean": mdae.mean(), "SA_mean": sa.mean(),
                          "beats_median_MdAE_in_%_of_splits": float((mdae < base).mean() * 100)}

# ---------- الحفظ ----------
def r(x): return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items()}

out = {"test_projects": len(te), "test_small_projects": int((te["UFP"] <= SMALL).sum()),
       "holdout": {n: {p: r(v) for p, v in d.items()} for n, d in holdout.items()},
       "repeated_cv_5x10": {n: {p: r(v) for p, v in d.items()} for n, d in cv.items()}}
(OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

table = pd.DataFrame([{"model": n, "part": p, **{f"holdout_{k}": v for k, v in r(holdout[n][p]).items()},
                       **{f"cv_{k}": v for k, v in r(cv[n][p]).items()}}
                      for n in MODELS for p in ("all", "small")])
table.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
print(json.dumps(out, ensure_ascii=False, indent=2))
