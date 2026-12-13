"""الحلقتان 1 و2: من الوظائف المصنفة إلى النقاط الوظيفية غير المعدّلة (UFP).

المصادر:
- أوزان IFPUG (Albrecht 1979، وتطوير IBM 1984).
- NESMA (ISO/IEC 24570): العد التقديري (الملفات منخفضة، العمليات متوسطة)
  والعد الإرشادي (35 لكل ILF و15 لكل EIF).

مدخل كل وظيفة قاموس بهذا الشكل:
    {"id": "R1", "name": "حجز موعد", "kind": "functional",
     "type": "EI", "complexity": "average", "duplicate_of": None}

kind: functional | non_functional | not_requirement
type: ILF | EIF | EI | EO | EQ | None (لم يُعرف)
complexity: low | average | high | None (لم يُعرف)
"""
from .trace import Step, Result

WEIGHTS = {
    "ILF": {"low": 7, "average": 10, "high": 15},
    "EIF": {"low": 5, "average": 7, "high": 10},
    "EI": {"low": 3, "average": 4, "high": 6},
    "EO": {"low": 4, "average": 5, "high": 7},
    "EQ": {"low": 3, "average": 4, "high": 6},
}
DATA_TYPES = {"ILF", "EIF"}
TRANSACTION_TYPES = {"EI", "EO", "EQ"}
INDICATIVE = {"ILF": 35, "EIF": 15}
METHODS = {"ifpug", "nesma_estimated", "nesma_indicative"}

# التعقيد الافتراضي حسب NESMA التقديري، ويُستخدم أيضًا عندما لا تذكر الوثيقة التعقيد
DEFAULT_COMPLEXITY = {t: "low" for t in DATA_TYPES} | {t: "average" for t in TRANSACTION_TYPES}


def _validate(fn):
    if fn.get("kind") not in {"functional", "non_functional", "not_requirement"}:
        raise ValueError(f"{fn.get('id')}: kind غير معروف: {fn.get('kind')!r}")
    t = fn.get("type")
    if t is not None and t not in WEIGHTS:
        raise ValueError(f"{fn.get('id')}: type غير معروف: {t!r}")
    c = fn.get("complexity")
    if c is not None and c not in {"low", "average", "high"}:
        raise ValueError(f"{fn.get('id')}: complexity غير معروف: {c!r}")


def size_functions(functions, method="nesma_estimated"):
    """يرجع Result قيمته UFP، ومعه سطر أثر لكل وظيفة، وقوائم المستبعد والمعلّق."""
    if method not in METHODS:
        raise ValueError(f"طريقة غير معروفة: {method!r}")

    res = Result(value=None)
    total = 0
    excluded, unresolved, to_adjustment = [], [], []

    for fn in functions:
        _validate(fn)
        fid, kind, t = fn["id"], fn["kind"], fn.get("type")

        # السياسة 1: نص ليس متطلبًا يُستبعد مع ذكر السبب
        if kind == "not_requirement":
            excluded.append(fid)
            res.steps.append(Step(1, "ليس متطلبًا: يُستبعد", {"id": fid}, 0, "سياسة مقدار"))
            continue

        # السياسة 2: المكرر يُعدّ مرة واحدة
        if fn.get("duplicate_of"):
            excluded.append(fid)
            res.steps.append(Step(1, f"مكرر من {fn['duplicate_of']}: يُعدّ مرة واحدة",
                                  {"id": fid}, 0, "سياسة مقدار"))
            continue

        # السياسة 3: غير الوظيفي لا يدخل في UFP، ويذهب لطبقة التعديل
        if kind == "non_functional":
            to_adjustment.append(fid)
            res.steps.append(Step(1, "غير وظيفي: خارج UFP، يُحال لطبقة التعديل",
                                  {"id": fid}, 0, "IFPUG: الحجم الوظيفي يقيس الوظائف فقط"))
            continue

        # السياسة 4: وظيفي لم يُعرف نوعه لا يُوزن، ويُعلَّق للاستيضاح
        if t is None:
            unresolved.append(fid)
            res.steps.append(Step(1, "نوع الوظيفة غير معروف: معلّق للاستيضاح، غير محتسب",
                                  {"id": fid}, 0, "سياسة مقدار", assumption=False,
                                  note="يظهر في مستوى 'غير قابل للتقدير'"))
            continue

        # الوزن حسب الطريقة
        if method == "nesma_indicative":
            pts = INDICATIVE.get(t, 0)
            rule = (f"NESMA إرشادي: {t} = {pts}" if pts
                    else f"NESMA إرشادي: العمليات ({t}) لا تُعدّ")
            res.steps.append(Step(2, rule, {"id": fid, "type": t}, pts, "ISO/IEC 24570"))
            total += pts
            continue

        given = fn.get("complexity")
        if method == "nesma_estimated":
            cx, assumed, src = DEFAULT_COMPLEXITY[t], False, "NESMA تقديري (ISO/IEC 24570)"
        elif given is None:  # ifpug بدون تعقيد مذكور
            cx, assumed, src = DEFAULT_COMPLEXITY[t], True, "افتراض: تعقيد NESMA الافتراضي"
        else:
            cx, assumed, src = given, False, "IFPUG"
        pts = WEIGHTS[t][cx]
        res.steps.append(Step(2, f"{t} {cx} = {pts}", {"id": fid, "type": t, "complexity": cx},
                              pts, src, assumption=assumed))
        total += pts

    res.value = total
    res.steps.append(Step(2, "UFP = مجموع الأوزان", {"method": method}, total, method))
    res.details = {"excluded": excluded, "unresolved": unresolved,
                   "to_adjustment": to_adjustment}
    if unresolved:
        res.warnings.append(f"{len(unresolved)} وظيفة معلّقة غير محتسبة: {unresolved}")
    return res
