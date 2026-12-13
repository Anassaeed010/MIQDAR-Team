"""الحلقتان 4 و5: التكلفة والمدة. حساب مباشر من الجهد، ودقتهما محكومة بدقة الحلقة 3."""
from .trace import Step, Result


def estimate_cost(hours, rate, overhead, rate_source="افتراض", overhead_source="افتراض"):
    """التكلفة = الساعات × الأجر × (1 + المصاريف)."""
    if hours < 0 or rate < 0 or overhead < 0:
        raise ValueError("القيم يجب ألا تكون سالبة")
    labor = hours * rate
    total = labor * (1 + overhead)
    return Result(total, [
        Step(4, f"{hours:g} س × {rate:g} ريال", {"hours": hours, "rate": rate}, labor,
             rate_source, assumption=(rate_source == "افتراض")),
        Step(4, f"+ مصاريف {overhead:.0%}", {"labor": labor, "overhead": overhead}, total,
             overhead_source, assumption=(overhead_source == "افتراض")),
    ])


def estimate_duration(hours, weekly_capacity, buffer_weeks=0.0, buffer_source="افتراض"):
    """المدة الدنيا حسب السعة، ثم المدة مع هامش الجدولة.

    المدة الدنيا تفترض أن كل الساعات تعمل بالتوازي بلا تبعيات؛
    الهامش يمثل التبعيات والانتظار (ملاحظة الدكتور لبراء).
    """
    if hours < 0 or weekly_capacity <= 0 or buffer_weeks < 0:
        raise ValueError("قيم غير صالحة للمدة")
    minimum = hours / weekly_capacity
    with_buffer = minimum + buffer_weeks
    return Result({"min_weeks": minimum, "weeks_with_buffer": with_buffer}, [
        Step(5, f"{hours:g} س ÷ {weekly_capacity:g} س/أسبوع", {"hours": hours,
             "weekly_capacity": weekly_capacity}, minimum, "مدخل المستخدم"),
        Step(5, f"+ هامش {buffer_weeks:g} أسبوع", {"min_weeks": minimum}, with_buffer,
             buffer_source, assumption=(buffer_source == "افتراض")),
    ])
