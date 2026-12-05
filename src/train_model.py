
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("\n========== EDUPULSE AI: MODEL TRAINING ==========")

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# 2. Select input features and target
FEATURES = [
    "attendance",
    "study_hours",
    "assignment_completion",
    "internal_marks",
    "previous_marks",
    "participation",
    "learning_consistency"
]

X = df[FEATURES]
y = df["final_marks"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Define models
models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=42
        ))
    ])
}

# 5. Train and evaluate
results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 3)
    })

    trained_models[name] = model

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# 6. Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# 7. Select best model using lowest MAE
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

# Save model and feature information
joblib.dump({
    "model": best_model,
    "features": FEATURES,
    "model_name": best_model_name
}, MODEL_DIR / "best_model.joblib")

print("\nBEST MODEL:", best_model_name)
print("Saved: models/best_model.joblib")
print("Saved: reports/model_comparison.csv")

# 8. Feature importance for tree-based models
if best_model_name in ["Decision Tree", "Random Forest"]:

    fitted_tree = best_model.named_steps["model"]

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": fitted_tree.feature_importances_
    }).sort_values("Importance", ascending=False)

    importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE:")
    print(importance.to_string(index=False))

print("\nMODEL TRAINING COMPLETED!")
print("==============================================")

