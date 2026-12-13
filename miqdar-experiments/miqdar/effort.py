"""الحلقة 3: من النقاط إلى الجهد (ساعة-شخص).

ساعة-شخص = شخص واحد يعمل ساعة واحدة. هي كمية العمل، لا الوقت على التقويم.
نماذج تعلم الآلة تُضاف هنا بعد فحص البيانات (التجارب E1 وما بعدها).
"""
from .trace import Step, Result


def _check_size(ufp):
    if ufp is None or ufp < 0:
        raise ValueError(f"حجم غير صالح: {ufp!r}")


def constant_rate(ufp, hours_per_fp, source="افتراض"):
    """المعدل الثابت: ساعات = النقاط × ساعات لكل نقطة."""
    _check_size(ufp)
    if hours_per_fp <= 0:
        raise ValueError("ساعات لكل نقطة يجب أن تكون موجبة")
    hours = ufp * hours_per_fp
    return Result(hours, [Step(3, f"{ufp} × {hours_per_fp} س/نقطة", {"ufp": ufp,
                  "hours_per_fp": hours_per_fp}, hours, source,
                  assumption=(source == "افتراض"))])


def power_law(ufp, a, b, source, valid_range=None):
    """المعادلة الأسية: ساعات = a × UFP^b.

    valid_range: (أدنى، أعلى) حجم في البيانات التي عُويِر عليها النموذج؛
    خارجه يصير التقدير استقراءً، فيُضاف تحذير.
    """
    _check_size(ufp)
    hours = a * ufp ** b
    res = Result(hours, [Step(3, f"{a} × {ufp}^{b}", {"ufp": ufp, "a": a, "b": b},
                              hours, source)])
    if valid_range and not (valid_range[0] <= ufp <= valid_range[1]):
        res.warnings.append(f"الحجم {ufp} خارج نطاق المعايرة {valid_range}: استقراء")
    return res
