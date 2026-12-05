
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
REPORTS_PATH = ROOT / "reports"
REPORTS_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== EDUPULSE AI: EDA ==========")

# 1. Dataset information
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN INFORMATION")
print(df.info())

# 2. Statistical summary
print("\n3. STATISTICAL SUMMARY")
print(df.describe().round(2))

# 3. Missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum())

# 4. Duplicate records
print("\n5. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 5. Performance category counts
print("\n6. PERFORMANCE DISTRIBUTION")
print(df["performance_category"].value_counts())

# 6. Average student statistics
print("\n7. AVERAGE STUDENT STATISTICS")
print(df[[
    "attendance",
    "study_hours",
    "assignment_completion",
    "internal_marks",
    "previous_marks",
    "final_marks"
]].mean().round(2))

# 7. Performance distribution chart
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="performance_category",
    order=["Needs Support", "Average", "Good", "Excellent"]
)
plt.title("Student Performance Distribution")
plt.xlabel("Performance Category")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(REPORTS_PATH / "performance_distribution.png")
plt.show()

# 8. Correlation heatmap
numeric_df = df.select_dtypes(include="number").drop(
    columns=["student_id"], errors="ignore"
)

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Student Academic Factors Correlation")
plt.tight_layout()
plt.savefig(REPORTS_PATH / "correlation_heatmap.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved in:", REPORTS_PATH)
