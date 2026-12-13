"""تحميل بيانات China بشكل موحد لكل التجارب."""
import hashlib
from pathlib import Path

import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "china.arff"
EXPECTED_MD5 = "e3782d76345c9fd863efa3eafedf7f3e"

# أعمدة تُعرف فقط بعد انتهاء المشروع أو مشتقة من الجهد (نتيجة D0) → ممنوعة كمدخلات
LEAKY = ["PDR_AFP", "PDR_UFP", "NPDR_AFP", "NPDU_UFP", "Duration", "N_effort"]
TARGET = "Effort"
SEED = 42


def load_china():
    if hashlib.md5(RAW.read_bytes()).hexdigest() != EXPECTED_MD5:
        raise RuntimeError("الملف لا يطابق النسخة المنشورة على Zenodo")
    data, _ = arff.loadarff(RAW)
    df = pd.DataFrame(data).astype(float)
    return df


def allowed_inputs(df):
    return [c for c in df.columns if c not in LEAKY + [TARGET, "ID"]]
