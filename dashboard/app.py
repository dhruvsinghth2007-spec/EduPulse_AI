
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from recommendations import generate_recommendations
from intervention import build_intervention_data

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="EduPulse AI | Student Intelligence",
    page_icon="🎓",
    layout="wide"
)

DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
INFLUENCE_PATH = ROOT / "reports" / "feature_influence.csv"

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
saved = load_model()

model = saved["model"]
features = saved["features"]

# -----------------------------------------
# DESIGN
# -----------------------------------------

st.markdown("""
<style>
.stApp {
    background: #0B1020;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #11182B;
}
[data-testid="stMetric"] {
    background: #151E33;
    border: 1px solid #273653;
    padding: 18px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #F8FAFC;
}
div[data-testid="stMetricValue"] {
    color: #A78BFA;
}
.stButton button {
    background: #7C3AED;
    color: white;
    border-radius: 8px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# SIDEBAR
# -----------------------------------------

st.sidebar.markdown("# 🎓 EduPulse AI")
st.sidebar.caption("Student Success Intelligence Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Student Intelligence",
        "What-If Simulator",
        "Model Insights",
        "Smart Intervention Centre"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI-powered academic analysis")
st.sidebar.caption("Dataset: 1,000 synthetic student records")

# -----------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------

def predict_marks(values):
    input_df = pd.DataFrame([values], columns=features)
    result = float(model.predict(input_df)[0])
    return round(max(0, min(100, result)), 2)

def category(marks):
    if marks >= 85:
        return "Excellent"
    elif marks >= 70:
        return "Good"
    elif marks >= 50:
        return "Average"
    return "Needs Support"

# -----------------------------------------
# PAGE 1: OVERVIEW
# -----------------------------------------

if page == "Executive Overview":

    st.title("Executive Overview")
    st.caption("A consolidated view of synthetic student academic performance.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", f"{len(df):,}")
    col2.metric("Average Marks", f"{df['final_marks'].mean():.2f}")
    col3.metric("Average Attendance", f"{df['attendance'].mean():.1f}%")
    col4.metric(
        "Students Needing Support",
        f"{(df['performance_category'] == 'Needs Support').sum()}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Performance Distribution")

        counts = df["performance_category"].value_counts().reindex(
            ["Needs Support", "Average", "Good", "Excellent"]
        ).fillna(0).reset_index()

        counts.columns = ["Category", "Students"]

        fig = px.pie(
            counts,
            names="Category",
            values="Students",
            hole=0.58,
            color_discrete_sequence=[
                "#F87171", "#FBBF24", "#60A5FA", "#34D399"
            ]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Marks Distribution")

        fig = px.histogram(
            df,
            x="final_marks",
            nbins=25,
            color_discrete_sequence=["#8B5CF6"]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Final Marks",
            yaxis_title="Number of Students"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Student Records Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

# -----------------------------------------
# PAGE 2: STUDENT INTELLIGENCE
# -----------------------------------------


elif page == "Student Intelligence":

    st.title("Student Intelligence")
    st.caption("Explore an individual synthetic student record.")

    student_id = st.selectbox(
        "Select Student ID",
        df["student_id"].tolist()
    )

    student = df[df["student_id"] == student_id].iloc[0]

    values = {feature: student[feature] for feature in features}

    prediction = predict_marks(values)

    a, b, c = st.columns(3)

    a.metric("Actual Final Marks", f"{student['final_marks']:.2f}")
    b.metric("AI Predicted Marks", f"{prediction:.2f}")
    c.metric("Predicted Category", category(prediction))

    st.divider()

    st.subheader("Academic Profile")

    profile = pd.DataFrame({
        "Factor": [
            "Attendance",
            "Study Hours",
            "Assignment Completion",
            "Internal Marks",
            "Previous Marks",
            "Participation",
            "Learning Consistency"
        ],
        "Value": [
            student["attendance"],
            student["study_hours"],
            student["assignment_completion"],
            student["internal_marks"],
            student["previous_marks"],
            student["participation"],
            student["learning_consistency"]
        ]
    })

    st.dataframe(profile, use_container_width=True, hide_index=True)

    st.info(
        "The prediction is an estimate generated from synthetic training data. "
        "It should not be used as the sole basis for academic decisions."
    )

    # -----------------------------------------
    # PERSONALIZED AI RECOMMENDATIONS
    # -----------------------------------------

    st.divider()

    st.subheader("Personalized AI Recommendations")

    st.caption(
        "Academic improvement suggestions based on the selected student's profile."
    )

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

    for index, item in enumerate(recommendations, start=1):

        priority = item["priority"]

        if priority == "High":
            st.error(
                f"**{index}. {item['area']} — High Priority**\n\n"
                f"{item['message']}"
            )

        elif priority == "Medium":
            st.warning(
                f"**{index}. {item['area']} — Medium Priority**\n\n"
                f"{item['message']}"
            )

        else:
            st.success(
                f"**{index}. {item['area']} — Low Priority**\n\n"
                f"{item['message']}"
            )


# -----------------------------------------
# PAGE 3: WHAT-IF SIMULATOR
# -----------------------------------------

elif page == "What-If Simulator":

    st.title("What-If Simulator")
    st.caption("Explore how different academic inputs change model predictions.")

    st.markdown("### Select a sample student")

    student_id = st.selectbox(
        "Student",
        df["student_id"].tolist(),
        key="sim_student"
    )

    student = df[df["student_id"] == student_id].iloc[0]

    values = {feature: float(student[feature]) for feature in features}

    st.markdown("### Modify academic factors")

    c1, c2 = st.columns(2)

    with c1:
        attendance = st.slider(
            "Attendance (%)", 45.0, 100.0,
            float(student["attendance"])
        )

        study_hours = st.slider(
            "Study Hours / Day", 0.5, 8.0,
            float(student["study_hours"])
        )

        assignments = st.slider(
            "Assignment Completion (%)", 0.0, 100.0,
            float(student["assignment_completion"])
        )

        internal = st.slider(
            "Internal Marks", 0.0, 100.0,
            float(student["internal_marks"])
        )

    with c2:
        previous = st.slider(
            "Previous Marks", 0.0, 100.0,
            float(student["previous_marks"])
        )

        participation = st.slider(
            "Participation", 0.0, 100.0,
            float(student["participation"])
        )

        consistency = st.slider(
            "Learning Consistency", 0.0, 100.0,
            float(student["learning_consistency"])
        )

    changed_values = {
        "attendance": attendance,
        "study_hours": study_hours,
        "assignment_completion": assignments,
        "internal_marks": internal,
        "previous_marks": previous,
        "participation": participation,
        "learning_consistency": consistency
    }

    original = predict_marks(values)
    simulated = predict_marks(changed_values)

    st.divider()
    st.subheader("Simulation Results")

    x, y, z = st.columns(3)

    x.metric("Original Prediction", f"{original:.2f}")
    y.metric("New Prediction", f"{simulated:.2f}")
    z.metric(
        "Prediction Difference",
        f"{simulated - original:+.2f}",
        delta=f"{simulated - original:+.2f}"
    )

    st.caption(
        "This is a model-based scenario, not a guaranteed causal outcome."
    )

# -----------------------------------------
# PAGE 4: MODEL INSIGHTS
# -----------------------------------------

elif page == "Model Insights":

    st.title("Model Insights")
    st.caption("Understand model performance and influential features.")

    if COMPARISON_PATH.exists():

        comparison = pd.read_csv(COMPARISON_PATH)

        st.subheader("Model Performance Comparison")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            comparison,
            x="Model",
            y="MAE",
            color="Model",
            title="Mean Absolute Error (Lower is Better)",
            color_discrete_sequence=["#8B5CF6", "#60A5FA", "#34D399"]
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    if INFLUENCE_PATH.exists():

        importance = pd.read_csv(INFLUENCE_PATH)

        st.subheader("Feature Influence")

        fig = px.bar(
            importance.sort_values("Absolute Influence"),
            x="Absolute Influence",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#A78BFA"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Influence values are absolute standardized regression "
            "coefficients, not causal effects."
        )

    st.info(
        "Current selected model: " + saved["model_name"]
    )

# -----------------------------------------
# PAGE 5: SMART INTERVENTION CENTRE
# -----------------------------------------

elif page == "Smart Intervention Centre":

    st.title("Smart Intervention Centre")

    st.caption(
        "Identify students who may need academic support "
        "and prioritize intervention."
    )

    # Generate intervention report
    intervention_df = build_intervention_data(df)

    # Calculate priority counts
    high_count = (intervention_df["priority"] == "High").sum()
    medium_count = (intervention_df["priority"] == "Medium").sum()
    low_count = (intervention_df["priority"] == "Low").sum()

    # -----------------------------------------
    # PRIORITY OVERVIEW
    # -----------------------------------------

    st.subheader("Student Support Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("High Priority", high_count)
    col2.metric("Medium Priority", medium_count)
    col3.metric("Low Priority", low_count)

    st.divider()

    # -----------------------------------------
    # PRIORITY DISTRIBUTION CHART
    # -----------------------------------------

    st.subheader("Priority Distribution")

    priority_summary = pd.DataFrame({
        "Priority": ["High", "Medium", "Low"],
        "Students": [high_count, medium_count, low_count]
    })

    fig = px.bar(
        priority_summary,
        x="Priority",
        y="Students",
        color="Priority",
        color_discrete_map={
            "High": "#EF4444",
            "Medium": "#F59E0B",
            "Low": "#10B981"
        },
        text="Students",
        title="Students by Support Priority"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------------------
    # STUDENT INTERVENTION TABLE
    # -----------------------------------------

    st.subheader("Students Requiring Attention")

    search_student = st.text_input(
        "Search Student ID",
        placeholder="Example: STU0534"
    )

    filtered_df = intervention_df.copy()

    if search_student:
        filtered_df = filtered_df[
            filtered_df["student_id"].str.contains(
                search_student,
                case=False,
                na=False
            )
        ]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------
    # INDIVIDUAL INTERVENTION DETAILS
    # -----------------------------------------

    st.subheader("Individual Student Intervention")

    selected_student_id = st.selectbox(
        "Select Student",
        intervention_df["student_id"].tolist()
    )

    selected_record = intervention_df[
        intervention_df["student_id"] == selected_student_id
    ].iloc[0]

    student = df[
        df["student_id"] == selected_student_id
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Final Marks",
        f"{student['final_marks']:.2f}/100"
    )

    b.metric(
        "Support Priority",
        selected_record["priority"]
    )

    c.metric(
        "High Priority Actions",
        int(selected_record["high_actions"])
    )

    st.markdown("### Recommended Intervention Areas")

    st.info(selected_record["suggested_intervention"])

    student_profile = {
        "attendance": student["attendance"],
        "study_hours": student["study_hours"],
        "assignment_completion": student["assignment_completion"],
        "internal_marks": student["internal_marks"],
        "previous_marks": student["previous_marks"],
        "participation": student["participation"],
        "learning_consistency": student["learning_consistency"]
    }

    student_recommendations = generate_recommendations(
        student_profile
    )

    for item in student_recommendations:

        if item["priority"] == "High":
            st.error(
                f"**{item['area']} — High Priority**\n\n"
                f"{item['message']}"
            )

        elif item["priority"] == "Medium":
            st.warning(
                f"**{item['area']} — Medium Priority**\n\n"
                f"{item['message']}"
            )

        else:
            st.success(
                f"**{item['area']} — Low Priority**\n\n"
                f"{item['message']}"
            )

    st.caption(
        "Support priorities are generated using initial rule-based "
        "thresholds on synthetic student data. They are suggestions "
        "for review, not validated academic risk assessments."
    )

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "EduPulse AI | Student Success Intelligence Platform | "
    "Prototype using synthetic data | Predictions are estimates."
)
