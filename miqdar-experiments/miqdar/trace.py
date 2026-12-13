"""سجل الأثر: كل خطوة في السلسلة تترك سطرًا يشرح ماذا حدث ولماذا.

هذا السجل هو "الاستدلال" في مقدار: الرقم النهائي آخر شيء يظهر، وقبله
يظهر كل ما بُني عليه.
"""
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Step:
    link: int            # رقم الحلقة (1..5)
    rule: str            # القاعدة التي طُبّقت
    inputs: dict         # ما دخل الخطوة
    output: Any          # ما خرج منها
    source: str = ""     # مصدر القاعدة أو المعامل (مرجع، افتراض، مدخل المستخدم)
    assumption: bool = False  # هل الخطوة مبنية على افتراض وليس على معلومة؟
    note: str = ""


@dataclass
class Result:
    value: Any
    steps: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "value": self.value,
            "steps": [asdict(s) for s in self.steps],
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }
