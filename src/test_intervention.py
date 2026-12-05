
import pandas as pd
from intervention import build_intervention_data

# Load student dataset
df = pd.read_csv("data/student_performance.csv")

# Generate intervention report
report = build_intervention_data(df)

# Display summary
print("\nEDUPULSE AI - SMART INTERVENTION REPORT")
print("=" * 55)

print("\nPRIORITY SUMMARY")
print("-" * 55)

print(report["priority"].value_counts())

print("\nTOP 10 STUDENTS REQUIRING ATTENTION")
print("-" * 55)

print(report.head(10).to_string(index=False))

# Save report
report.to_csv("reports/intervention_report.csv", index=False)

print("\nReport saved successfully!")
