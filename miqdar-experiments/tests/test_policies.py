"""اختبارات سياسات مقدار: كل حالة غريبة لها سلوك مكتوب، وهنا نتحقق أن الحاسبة تلتزم به.

التشغيل:  python -m pytest -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from miqdar import (size_functions, constant_rate, power_law,
                    estimate_cost, estimate_duration, WEIGHTS)


def fn(id_, kind="functional", type_=None, complexity=None, **kw):
    return {"id": id_, "kind": kind, "type": type_, "complexity": complexity, **kw}


# ---------- الحلقتان 1 و2: التحجيم ----------
def test_ifpug_weights_table_matches_standard():
    assert WEIGHTS["ILF"] == {"low": 7, "average": 10, "high": 15}
    assert WEIGHTS["EIF"] == {"low": 5, "average": 7, "high": 10}
    assert WEIGHTS["EI"] == {"low": 3, "average": 4, "high": 6}
    assert WEIGHTS["EO"] == {"low": 4, "average": 5, "high": 7}
    assert WEIGHTS["EQ"] == {"low": 3, "average": 4, "high": 6}


def test_nesma_estimated_ignores_given_complexity():
    # NESMA التقديري: الملفات منخفضة والعمليات متوسطة مهما ذُكر
    r = size_functions([fn("a", type_="ILF", complexity="high"),
                        fn("b", type_="EI", complexity="high")], "nesma_estimated")
    assert r.value == 7 + 4


def test_nesma_indicative_counts_files_only():
    r = size_functions([fn("a", type_="ILF"), fn("b", type_="EIF"), fn("c", type_="EI")],
                       "nesma_indicative")
    assert r.value == 35 + 15


def test_ifpug_missing_complexity_is_flagged_as_assumption():
    r = size_functions([fn("a", type_="EO")], "ifpug")
    weight_steps = [s for s in r.steps if s.link == 2 and s.inputs.get("id") == "a"]
    assert r.value == 5 and weight_steps[0].assumption is True


def test_not_requirement_excluded_with_reason():
    r = size_functions([fn("h", kind="not_requirement"), fn("a", type_="EQ")], "nesma_estimated")
    assert r.value == 4 and "h" in r.details["excluded"]


def test_duplicate_counted_once():
    r = size_functions([fn("a", type_="EI"), fn("a2", type_="EI", duplicate_of="a")],
                       "nesma_estimated")
    assert r.value == 4 and "a2" in r.details["excluded"]


def test_non_functional_goes_to_adjustment_not_ufp():
    r = size_functions([fn("sec", kind="non_functional"), fn("a", type_="EI")],
                       "nesma_estimated")
    assert r.value == 4 and r.details["to_adjustment"] == ["sec"]


def test_unknown_type_is_unresolved_and_warned_never_silent():
    r = size_functions([fn("ai")], "nesma_estimated")
    assert r.value == 0 and r.details["unresolved"] == ["ai"] and r.warnings


@pytest.mark.parametrize("bad", [fn("x", kind="feature"), fn("x", type_="API"),
                                 fn("x", type_="EI", complexity="huge")])
def test_invalid_input_rejected(bad):
    with pytest.raises(ValueError):
        size_functions([bad])


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        size_functions([], "cosmic")


# ---------- الحلقة 3: الجهد ----------
def test_effort_grows_with_size():
    # أخطر ملاحظة للدكتور: حجمان مختلفان لا يعطيان نفس التقدير
    assert power_law(90, 25.79, 0.786, "A").value > power_law(74, 25.79, 0.786, "A").value
    assert constant_rate(90, 5).value > constant_rate(74, 5).value


def test_extrapolation_warning_outside_calibration_range():
    r = power_law(20_000, 25.79, 0.786, "A", valid_range=(9, 17_518))
    assert r.warnings


@pytest.mark.parametrize("bad", [-1, None])
def test_invalid_size_rejected(bad):
    with pytest.raises(ValueError):
        constant_rate(bad, 5)


# ---------- الحلقتان 4 و5 ----------
def test_ch1_example_cost():
    assert estimate_cost(360, 120, 0.10).value == pytest.approx(47_520)


def test_ch1_example_duration():
    d = estimate_duration(360, 50, 2).value
    assert d["min_weeks"] == pytest.approx(7.2) and d["weeks_with_buffer"] == pytest.approx(9.2)


def test_negative_cost_inputs_rejected():
    with pytest.raises(ValueError):
        estimate_cost(-1, 120, 0.1)


def test_zero_capacity_rejected():
    with pytest.raises(ValueError):
        estimate_duration(100, 0)
