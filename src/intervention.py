
import pandas as pd
from recommendations import generate_recommendations


def build_intervention_data(df):

    intervention_records = []

    for _, student in df.iterrows():

        student_profile = {
            "attendance": student["attendance"],
            "study_hours": student["study_hours"],
            "assignment_completion": student["assignment_completion"],
            "internal_marks": student["internal_marks"],
            "previous_marks": student["previous_marks"],
            "participation": student["participation"],
            "learning_consistency": student["learning_consistency"]
        }

        recommendations = generate_recommendations(student_profile)

        high_actions = [
            item["area"] for item in recommendations
            if item["priority"] == "High"
        ]

        medium_actions = [
            item["area"] for item in recommendations
            if item["priority"] == "Medium"
        ]

        if high_actions:
            priority = "High"
            action = ", ".join(high_actions)

        elif medium_actions:
            priority = "Medium"
            action = ", ".join(medium_actions)

        else:
            priority = "Low"
            action = "Continue regular academic monitoring"

        intervention_records.append({
            "student_id": student["student_id"],
            "final_marks": student["final_marks"],
            "priority": priority,
            "high_actions": len(high_actions),
            "medium_actions": len(medium_actions),
            "suggested_intervention": action
        })

    result = pd.DataFrame(intervention_records)

    priority_order = {"High": 0, "Medium": 1, "Low": 2}

    result["sort_order"] = result["priority"].map(priority_order)

    result = result.sort_values(
        by=["sort_order", "high_actions", "medium_actions"],
        ascending=[True, False, False]
    )

    return result.drop(columns=["sort_order"]).reset_index(drop=True)
