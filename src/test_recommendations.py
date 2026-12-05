
import pandas as pd
from recommendations import generate_recommendations

# Load our synthetic student dataset
df = pd.read_csv("data/student_performance.csv")

# Select one student for testing
student = df.iloc[0]

# Extract the required academic features
student_profile = {
    "attendance": student["attendance"],
    "study_hours": student["study_hours"],
    "assignment_completion": student["assignment_completion"],
    "internal_marks": student["internal_marks"],
    "previous_marks": student["previous_marks"],
    "participation": student["participation"],
    "learning_consistency": student["learning_consistency"]
}

# Generate personalized recommendations
recommendations = generate_recommendations(student_profile)

# Display student information
print("\nEDUPULSE AI - STUDENT RECOMMENDATION REPORT")
print("=" * 55)

print("Student ID:", student["student_id"])
print("Actual Final Marks:", student["final_marks"])
print("Performance Category:", student["performance_category"])

print("\nPERSONALIZED RECOMMENDATIONS")
print("-" * 55)

if recommendations:
    for i, item in enumerate(recommendations, start=1):
        print(f"\n{i}. {item['area']}")
        print("Priority:", item["priority"])
        print("Action:", item["message"])
