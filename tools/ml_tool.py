import os
import joblib
import pandas as pd

MODEL_PATH = "artifacts/model.joblib"

ALLOWED_INTENTS = [
    "PERSONAL",
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "HOMEIMPROVEMENT",
    "DEBTCONSOLIDATION",
]

# تحميل الموديل مرة واحدة لو موجود
_model = None


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_credit_risk(
    age: int,
    annual_income: float,
    employment_years: float,
    loan_amount: float,
    loan_intent: str,
    previous_default: bool,
) -> dict:
    """Predict borrower credit risk category and default probability using the trained ML model."""
    try:
        # 1. التحقق من صحة المدخلات حسب الـ Contract
        if isinstance(age, bool) or not isinstance(age, int) or not (18 <= age <= 100):
            return {"status": "error", "message": "age must be an integer between 18 and 100"}

        if isinstance(annual_income, bool) or not isinstance(annual_income, (int, float)) or annual_income <= 0:
            return {"status": "error", "message": "annual_income must be > 0"}

        if isinstance(employment_years, bool) or not isinstance(employment_years, (int, float)) or not (0 <= employment_years <= 60):
            return {"status": "error", "message": "employment_years must be between 0 and 60"}

        if isinstance(loan_amount, bool) or not isinstance(loan_amount, (int, float)) or loan_amount <= 0:
            return {"status": "error", "message": "loan_amount must be > 0"}

        if not isinstance(loan_intent, str) or loan_intent.upper() not in ALLOWED_INTENTS:
            return {
                "status": "error",
                "message": f"loan_intent must be one of: {', '.join(ALLOWED_INTENTS)}",
            }

        if not isinstance(previous_default, bool):
            return {"status": "error", "message": "previous_default must be a boolean (true or false)"}

        clean_intent = loan_intent.upper()

        # 2. تجهيز البيانات بنفس أسماء الأعمدة اللي الموديل اتدرب عليها
        input_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "annual_income": float(annual_income),
                    "employment_years": float(employment_years),
                    "loan_amount": float(loan_amount),
                    "loan_intent": clean_intent,
                    "previous_default": 1 if previous_default else 0,
                }
            ]
        )

        # 3. التوقع باستخدام الموديل
        model = _load_model()
        # predict_proba بترجع [احتمال السداد, احتمال التعثر] فبناخد [0][1]
        default_prob = float(model.predict_proba(input_df)[0][1])

        # 4. تصنيف المخاطرة وحساب نسبة القرض للدخل
        if default_prob < 0.35:
            risk_category = "Low"
        elif default_prob <= 0.65:
            risk_category = "Medium"
        else:
            risk_category = "High"

        loan_to_income_ratio = round(float(loan_amount) / float(annual_income), 4)

        # 5. إرجاع النتيجة بنفس شكل الـ Contract بالحرف
        return {
            "status": "ok",
            "risk_category": risk_category,
            "default_probability": round(default_prob, 4),
            "loan_to_income_ratio": loan_to_income_ratio,
            "inputs_used": {
                "age": age,
                "annual_income": float(annual_income),
                "employment_years": float(employment_years),
                "loan_amount": float(loan_amount),
                "loan_intent": clean_intent,
                "previous_default": previous_default,
            },
        }

    except Exception as e:
        return {"status": "error", "message": f"Unexpected error: {str(e)}"}


if __name__ == "__main__":
    import json

    print("=== 3 VALID TESTS ===")
    valid_tests = [
        # 1. حالة مخاطرة عالية (قرض كبير مقارنة بالدخل)
        {"age": 30, "annual_income": 180000, "employment_years": 2, "loan_amount": 300000, "loan_intent": "PERSONAL", "previous_default": False},
        # 2. حالة مخاطرة قليلة (دخل كويس وقرض صغير)
        {"age": 35, "annual_income": 250000, "employment_years": 8, "loan_amount": 20000, "loan_intent": "EDUCATION", "previous_default": False},
        # 3. حالة فيها تعثر سابق
        {"age": 28, "annual_income": 60000, "employment_years": 1, "loan_amount": 25000, "loan_intent": "MEDICAL", "previous_default": True},
    ]

    for i, t in enumerate(valid_tests, 1):
        print(f"\nValid Test {i}:")
        print(json.dumps(predict_credit_risk(**t), indent=2))

    print("\n=== 3 INVALID TESTS ===")
    invalid_tests = [
        # 1. عمر بالسالب
        {"age": -5, "annual_income": 100000, "employment_years": 3, "loan_amount": 50000, "loan_intent": "PERSONAL", "previous_default": False},
        # 2. غرض قرض مش موجود في الـ Contract
        {"age": 30, "annual_income": 100000, "employment_years": 3, "loan_amount": 50000, "loan_intent": "CAR", "previous_default": False},
        # 3. دخل بصفر
        {"age": 30, "annual_income": 0, "employment_years": 3, "loan_amount": 50000, "loan_intent": "PERSONAL", "previous_default": False},
    ]

    for i, t in enumerate(invalid_tests, 1):
        print(f"\nInvalid Test {i}:")
        print(json.dumps(predict_credit_risk(**t), indent=2))