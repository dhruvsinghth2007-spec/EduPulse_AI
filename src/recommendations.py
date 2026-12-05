
def generate_recommendations(student):
    """
    Generate personalized academic recommendations
    based on a student's performance indicators.
    """

    recommendations = []

    # 1. Attendance analysis
    if student["attendance"] < 75:
        recommendations.append({
            "area": "Attendance",
            "priority": "High",
            "message": "Attend classes regularly and aim for at least 75% attendance."
        })

    # 2. Study hours analysis
    if student["study_hours"] < 2:
        recommendations.append({
            "area": "Study Habits",
            "priority": "High",
            "message": "Start with 2 hours of focused self-study every day."
        })

    # 3. Assignment analysis
    if student["assignment_completion"] < 70:
        recommendations.append({
            "area": "Assignments",
            "priority": "Medium",
            "message": "Complete pending assignments and follow submission deadlines."
        })

    # 4. Internal marks analysis
    if student["internal_marks"] < 50:
        recommendations.append({
            "area": "Internal Assessment",
            "priority": "High",
            "message": "Revise important topics and practise previous assessment questions."
        })

    # 5. Participation analysis
    if student["participation"] < 40:
        recommendations.append({
            "area": "Class Participation",
            "priority": "Medium",
            "message": "Participate in classroom discussions and ask questions."
        })

    # 6. Learning consistency analysis
    if student["learning_consistency"] < 50:
        recommendations.append({
            "area": "Learning Consistency",
            "priority": "Medium",
            "message": "Create a weekly study timetable and follow it consistently."
        })

    # 7. Previous academic performance
    if student["previous_marks"] < 50:
        recommendations.append({
            "area": "Academic Foundation",
            "priority": "Medium",
            "message": "Revise foundational concepts and seek help with difficult topics."
        })

    # Positive feedback when no improvement flags are triggered
    if not recommendations:
        recommendations.append({
            "area": "Overall Performance",
            "priority": "Low",
            "message": "Good progress! Maintain your current learning habits."
        })

    return recommendations


# Test student profile
if __name__ == "__main__":

    sample_student = {
        "attendance": 58,
        "study_hours": 1.5,
        "assignment_completion": 45,
        "internal_marks": 42,
        "previous_marks": 55,
        "participation": 35,
        "learning_consistency": 40
    }

    results = generate_recommendations(sample_student)

    print("\nEDUPULSE AI - PERSONALIZED RECOMMENDATIONS")
    print("-" * 50)

    for index, item in enumerate(results, start=1):
        print(f"\n{index}. Area: {item['area']}")
        print(f"   Priority: {item['priority']}")
        print(f"   Recommendation: {item['message']}")
