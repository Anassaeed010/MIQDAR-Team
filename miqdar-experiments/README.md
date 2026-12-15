# مقدار — بيئة التجارب

كل رقم في تقرير مقدار يجب أن يخرج من هنا بأمر واحد، ويعطي نفس النتيجة كل مرة.

## التشغيل لأول مرة

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q            # اختبارات السياسات
python runs/E0_chain.py        # E0: الحاسبة تعيد مثال الفصل الأول
python runs/D0_profile_china.py  # D0: فحص بيانات China (يحتاج data/raw/china.arff)
python runs/E1_size_sensitivity.py  # E1: هل يتغير التقدير مع الحجم؟
python runs/E2_accuracy.py          # E2: هل التقدير دقيق على مشاريع لم يرها؟
python runs/gb_vs_median.py         # القسم 2.7.4: لماذا خسر Gradient Boosting أمام الوسيط؟
```

## الهيكل

| المجلد | المحتوى |
|---|---|
| `miqdar/` | الحاسبة: دالة لكل حلقة، وكل دالة ترجع القيمة مع سجل أثر |
| `tests/` | سياسات الحالات الغريبة كاختبارات |
| `runs/` | سكربت لكل تجربة، ونتائجها في `runs/out/<التجربة>/` |
| `data/raw/` | البيانات الأصلية كما نُشرت، لا تُعدَّل |
| `data/examples/` | أمثلة توضيحية |

## سلسلة التقدير

| الحلقة | الملف | من ← إلى |
|---|---|---|
| 1-2 | `miqdar/sizing.py` | وظائف مصنفة ← UFP (IFPUG / NESMA تقديري / NESMA إرشادي) |
| 3 | `miqdar/effort.py` | UFP ← ساعة-شخص |
| 4-5 | `miqdar/cost_duration.py` | ساعات ← ريال، وأسابيع |

## قواعد ثابتة

1. الملف في `data/raw/` لا يُعدَّل، وبصمته تُفحص في D0.
2. المدخلات المسموحة للنموذج هي فقط ما يُعرف قبل بدء المشروع (D0 يحدد الممنوع).
3. أي عشوائية ببذرة ثابتة.
4. لا يُكتب رقم في التقرير ما لم يخرج من سكربت هنا.

## البيانات

China: Effort Estimation Dataset — https://zenodo.org/record/268446 (CC BY 4.0)
