import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. قراءة الداتا
DATA_PATH = "data/credit_risk_dataset.csv"
MODEL_PATH = "artifacts/model.joblib"

df = pd.read_csv(DATA_PATH)

# 2. اختيار الـ 6 أعمدة المطلوبة فقط + عمود الهدف (بدون loan_grade و loan_int_rate)
columns_map = {
    "person_age": "age",
    "person_income": "annual_income",
    "person_emp_length": "employment_years",
    "loan_amnt": "loan_amount",
    "loan_intent": "loan_intent",
    "cb_person_default_on_file": "previous_default",
    "loan_status": "loan_status",
}
df = df[list(columns_map.keys())].rename(columns=columns_map)

# 3. تنظيف الداتا حسب متطلبات المشروع
df = df[(df["age"] >= 18) & (df["age"] <= 100)]
df["employment_years"] = df["employment_years"].fillna(df["employment_years"].median())
df = df[(df["employment_years"] >= 0) & (df["employment_years"] <= 60)]
df = df[(df["annual_income"] > 0) & (df["loan_amount"] > 0)]

# تحويل previous_default من 'Y'/'N' إلى 1/0
df["previous_default"] = df["previous_default"].map({"Y": 1, "N": 0})
df = df.dropna()

# 4. فصل الـ Features (X) عن الـ Target (y)
feature_cols = [
    "age",
    "annual_income",
    "employment_years",
    "loan_amount",
    "loan_intent",
    "previous_default",
]
X = df[feature_cols]
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. بناء الـ Pipeline (OneHotEncoder لـ loan_intent + RandomForestClassifier)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["loan_intent"]),
    ],
    remainder="passthrough",
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# 6. تدريب الموديل
pipeline.fit(X_train, y_train)
accuracy = pipeline.score(X_test, y_test)
print(f"Model trained successfully! Test Accuracy: {accuracy:.2f}")

# 7. حفظ الموديل في artifacts/model.joblib
os.makedirs("artifacts", exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
