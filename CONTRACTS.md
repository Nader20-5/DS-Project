# API Contract — Credit Risk Assessment Assistant

## القواعد العامة

1. كل أداة = دالة بايثون واحدة ترجع **dict** (يتحول لـ JSON).
2. كل رد فيه `status` = `"ok"` أو `"error"`.
3. الأداة **ما ترميش exception أبداً**؛ أي خطأ يرجع بالشكل ده:
   ```json
   {"status": "error", "message": "annual_income must be > 0"}
   ```
4. رسالة الخطأ تقول للـ LLM يصلّح إيه (مثلاً القيم المسموحة).
5. كل أداة تشتغل لوحدها من غير ما تستورد من أداة تانية أو من الـ agent.
6. الاحتمالات بين 0 و1، والمبالغ أرقام من غير رموز عملة.

---

## 1) ML Tool — `tools/ml_tool.py`

```python
def predict_credit_risk(
    age: int,
    annual_income: float,
    employment_years: float,
    loan_amount: float,
    loan_intent: str,
    previous_default: bool,
) -> dict
```

**المدخلات**

| الحقل | النوع | القيود |
|---|---|---|
| `age` | int | من 18 لـ 100 |
| `annual_income` | float | أكبر من 0 |
| `employment_years` | float | من 0 لـ 60 |
| `loan_amount` | float | أكبر من 0 |
| `loan_intent` | str | `PERSONAL` / `EDUCATION` / `MEDICAL` / `VENTURE` / `HOMEIMPROVEMENT` / `DEBTCONSOLIDATION` |
| `previous_default` | bool | سبق التعثر أو لا |

**نجاح**
```json
{
  "status": "ok",
  "risk_category": "High",
  "default_probability": 0.78,
  "loan_to_income_ratio": 0.65,
  "inputs_used": {"age": 30, "annual_income": 180000, "employment_years": 2,
                  "loan_amount": 300000, "loan_intent": "PERSONAL",
                  "previous_default": false}
}
```
- `risk_category`: احتمال < 0.35 → `Low`، من 0.35 لـ 0.65 → `Medium`، أكتر من 0.65 → `High`
- `loan_to_income_ratio = loan_amount / annual_income` (بتتحسب جوه الدالة)

**فشل**
```json
{"status": "error", "message": "loan_intent must be one of: PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION"}
```

---

## 2) RAG Tool (ChromaDB) — `tools/rag_tool.py`

```python
def search_lending_policies(query: str, k: int = 3) -> dict
```

**المدخلات**

| الحقل | النوع | القيود |
|---|---|---|
| `query` | str | مش فاضي، حد أقصى 500 حرف |
| `k` | int | من 1 لـ 5 (الافتراضي 3) |

**نجاح**
```json
{
  "status": "ok",
  "query": "how to reduce debt to income ratio",
  "results": [
    {"text": "To reduce your DTI ...", "source": "dti_explained.txt", "score": 0.82}
  ]
}
```
- النتائج مرتبة من الأعلى score للأقل.
- مفيش نتائج: `status: "ok"` مع `"results": []`.

**فشل**
```json
{"status": "error", "message": "query must not be empty"}
```

---

## 3) Graph Tool (Neo4j) — `tools/graph_tool.py`

```python
def query_loan_graph(loan_product: str, question_type: str) -> dict
```

**المدخلات**

| الحقل | النوع | القيم المسموحة |
|---|---|---|
| `loan_product` | str | `Personal Loan` / `Secured Loan` / `SME Business Loan` / `Education Loan` |
| `question_type` | str | `documents` / `requirements` / `policies` / `alternatives` |

**نجاح**
```json
{
  "status": "ok",
  "loan_product": "Personal Loan",
  "question_type": "documents",
  "results": [
    {"item": "National ID", "detail": null},
    {"item": "Salary Statement", "detail": null}
  ]
}
```
- `results` دايماً قائمة عناصر، كل عنصر فيه `item` و`detail` (`detail` ممكن تبقى `null`).
- معنى الحقول حسب `question_type`:
  - `documents` ← `item` = اسم المستند
  - `requirements` ← `item` = اسم الشرط، `detail` = وصفه
  - `policies` ← `item` = اسم السياسة، `detail` = ملخصها
  - `alternatives` ← `item` = اسم القرض البديل
- مفيش علاقات: `"results": []`.

**فشل**
```json
{
  "status": "error",
  "message": "Unknown loan_product 'Car Loan'.",
  "available_loan_products": ["Personal Loan", "Secured Loan", "SME Business Loan", "Education Loan"]
}
```
وعند فشل الاتصال: `{"status": "error", "message": "Graph database unavailable"}`

---

## 4) الواجهة بين الـ Agent والأدوات

**أسماء الأدوات اللي الـ LLM بيشوفها**

| اسم الأداة | الملف |
|---|---|
| `predict_credit_risk` | `tools/ml_tool.py` |
| `search_lending_policies` | `tools/rag_tool.py` |
| `query_loan_graph` | `tools/graph_tool.py` |

**الـ Tool Node** ينفذ الأداة جوه `try/except`، ويحوّل أي exception لـ `{"status":"error","message":...}`، ويرجّع النتيجة للـ LLM كـ JSON string.

**الـ State** (`agent/state.py`)
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int      # يبدأ من 0، الحد الأقصى 5
    tool_logs: list     # قائمة Log Entries
```

**Log Entry** (سطر لكل iteration)
```json
{
  "iteration": 2,
  "reasoning": "optional short text",
  "action": "predict_credit_risk",
  "tool_input": {"loan_amount": 150000},
  "tool_output": {"status": "ok", "risk_category": "Low"},
  "timestamp": "2026-11-28T15:00:00+02:00"
}
```
- `action` ∈ اسم أداة | `"ask_user"` | `"final_answer"`
- لو `ask_user` أو `final_answer`: `tool_input` و`tool_output` = `null`.

---

## كل عضو المفروض يعمل إيه

### العضو 1 — ML Tool
- ينضف داتا Credit Risk ويدرّب `RandomForestClassifier` داخل sklearn Pipeline (فيه OneHotEncoder لـ `loan_intent`) ويحفظه بـ `joblib`.
- يكتب `predict_credit_risk` بالتوقيع والمخرجات في القسم 1، مع validation للمدخلات.
- **الملفات:** `scripts/train_model.py`، `tools/ml_tool.py`، `artifacts/model.joblib`

### العضو 2 — ChromaDB Tool
- يجهز 6-8 ملفات سياسات نصية في `data/policies/`.
- يعمل chunking وembeddings ويخزنهم في ChromaDB مع `metadata={"source": filename}`.
- يكتب `search_lending_policies` بالتوقيع والمخرجات في القسم 2.
- **الملفات:** `scripts/build_chroma.py`، `tools/rag_tool.py`، `artifacts/chroma_db/`

### العضو 3 — Neo4j Tool
- يصمم الـ Graph: `LoanProduct`، `EligibilityCondition`، `Document`، `Policy` والعلاقات `REQUIRES_DOC`، `HAS_CONDITION`، `GOVERNED_BY`، `ALTERNATIVE_TO`.
- يكتب سكريبت بناء الـ Graph بـ `MERGE` (يتشغل أكتر من مرة بنفس النتيجة).
- يكتب `query_loan_graph` بـ Cypher queries جاهزة بـ parameters (الـ LLM مش بيكتب Cypher).
- **الملفات:** `scripts/setup_neo4j.py`، `tools/graph_tool.py`

### العضو 4 — LangGraph Core (الـ Graph)
- يهيّئ الـ LLM ويربط الأدوات الثلاث بيه (`bind_tools`).
- يبني `AgentState`، والـ `llm_node`، والـ conditional edge، وعدّاد الـ iterations (حد أقصى 5).
- في الـ iteration الأخيرة يجبر الـ LLM على إجابة نهائية فيها "اللي لقيته واللي لسه مش محلول".
- **الملفات:** `agent/state.py`، `agent/graph.py`

### العضو 5 — Prompt + Tool Node + Error Handling
- يكتب الـ System Prompt: مساعد استرشادي، يسأل لو في بيانات ناقصة، يعتمد على نتايج الأدوات بس، ما يألفش أرقام، يختم بـ disclaimer.
- يكتب docstrings/وصف الأدوات اللي الـ LLM بيختار منها.
- يبني الـ Tool Node بـ `try/except` ويحوّل النتايج لـ JSON ويبعتها للـ logger.
- **الملفات:** `agent/prompts.py`، الـ Tool Node (جوه `agent/graph.py` أو ملف منفصل)

### العضو 6 — Logger + UI + Docs + Tests
- يكتب الـ logger بشكل Log Entry في القسم 4 ويحفظ كل run في `tests/test_logs/`.
- يبني واجهة CLI أو Streamlit.
- يكتب الـ README ويرسم الـ Architecture Diagram.
- يشغّل سيناريوهات الاختبار (بيانات كاملة، بيانات ناقصة، سؤال نظري، مدخلات غلط، استنفاد الـ 5 iterations، اسم قرض مش موجود) ويحفظ اللوجات.
- **الملفات:** `agent/logger.py`، `app.py`، `README.md`، Diagram، `tests/test_logs/`
