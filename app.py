"""
app.py
------
Streamlit dashboard for the AI Student Performance Predictor.

Features:
- Interactive student input form with validation and error handling
- Real ML prediction using the trained Scikit-learn Pipeline (`model.pkl`)
- Performance categorization: Excellent, Good, Average, Needs Improvement
- Student-specific comparison and percentile visualizations
- Cohort-level Student Performance Analytics section
- Held-out test set Model Performance & Evaluation diagnostics
"""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

from train_model import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    categorize_performance,
)


# Configure consistent visual styling for Matplotlib and Seaborn
sns.set_theme(style="whitegrid", palette="deep")

CATEGORY_ORDER = ["Needs Improvement", "Average", "Good", "Excellent"]
CATEGORY_COLORS = {
    "Excellent": "#16a34a",
    "Good": "#2563eb",
    "Average": "#d97706",
    "Needs Improvement": "#dc2626",
}


def validate_student_input(
    student_name: str,
    attendance_percentage: float,
    internal_marks: float,
    assignment_marks: float,
    previous_gpa: float,
    study_hours_per_day: float,
) -> tuple[bool, list[str]]:
    """
    Validate all user-provided student inputs.

    Returns:
        (is_valid, error_messages)
    """
    errors: list[str] = []

    cleaned_name = (student_name or "").strip()
    if not cleaned_name:
        errors.append("Student name cannot be empty.")
    elif len(cleaned_name) < 2:
        errors.append("Student name must be at least 2 characters long.")
    elif len(cleaned_name) > 80:
        errors.append("Student name must be 80 characters or fewer.")
    elif not any(ch.isalpha() for ch in cleaned_name):
        errors.append("Student name must contain alphabetic characters.")

    numeric_rules = [
        ("Attendance percentage", attendance_percentage, 0.0, 100.0),
        ("Internal marks", internal_marks, 0.0, 100.0),
        ("Assignment marks", assignment_marks, 0.0, 100.0),
        ("Previous semester GPA", previous_gpa, 0.0, 10.0),
        ("Study hours per day", study_hours_per_day, 0.0, 16.0),
    ]

    for label, value, min_val, max_val in numeric_rules:
        if value is None or np.isnan(value):
            errors.append(f"{label} must be a valid number.")
        elif not (min_val <= float(value) <= max_val):
            errors.append(f"{label} must be between {min_val:g} and {max_val:g}.")

    return len(errors) == 0, errors


@st.cache_resource
def load_trained_model(model_path: Path = MODEL_PATH):
    """Load the trained Scikit-learn Pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path.name}'. "
            "Run `python train_model.py` first to train and save the model."
        )
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    if not hasattr(model, "predict"):
        raise ValueError("Loaded object from model.pkl does not support `.predict()`.")
    return model


@st.cache_data
def load_student_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the student dataset and add performance category labels for analytics."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{csv_path.name}'. "
            "Make sure student_data.csv is in the project folder."
        )

    df = pd.read_csv(csv_path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=required).copy()
    df["performance_category"] = df[TARGET_COLUMN].apply(categorize_performance)
    return df


def predict_student_marks(model, student_features: dict[str, float]) -> tuple[float, str]:
    """
    Predict expected final marks using the trained ML pipeline
    and assign a performance category.
    """
    input_df = pd.DataFrame([student_features], columns=FEATURE_COLUMNS)
    raw_prediction = float(model.predict(input_df)[0])
    # Clamp predicted marks to realistic [0, 100] bounds
    predicted_marks = float(np.clip(raw_prediction, 0.0, 100.0))
    category = categorize_performance(predicted_marks)
    return round(predicted_marks, 2), category


def generate_recommendations(features: dict[str, float], predicted_marks: float) -> list[str]:
    """Create practical, metric-driven recommendations based on student inputs."""
    tips: list[str] = []

    if features["attendance_percentage"] < 75:
        tips.append(
            "Increase class attendance above 75% — consistent attendance strongly correlates with higher final scores."
        )
    if features["internal_marks"] < 65:
        tips.append(
            "Focus on internal assessments and quizzes to build a stronger mid-term foundation."
        )
    if features["assignment_marks"] < 70:
        tips.append(
            "Dedicate extra care to assignments; timely, thorough submissions provide reliable score gains."
        )
    if features["study_hours_per_day"] < 3.0:
        tips.append(
            "Try increasing focused daily study time to at least 3–4 hours with structured practice."
        )
    if features["previous_gpa"] < 6.5:
        tips.append(
            "Review core prerequisite concepts from the previous semester and seek peer or faculty mentoring."
        )

    if not tips:
        if predicted_marks >= 85:
            tips.append(
                "Strong all-around academic habits! Maintain your current consistency and challenge yourself with past exam papers."
            )
        else:
            tips.append(
                "Balanced academic profile. Refining exam-time revision and mock tests can push your score into the Excellent tier."
            )

    return tips


def plot_student_vs_benchmark(student_features: dict[str, float], df: pd.DataFrame) -> plt.Figure:
    """Plot the student's input metrics compared to cohort and Excellent-tier averages."""
    excellent_df = df[df["performance_category"] == "Excellent"]
    if excellent_df.empty:
        excellent_df = df

    # Normalize GPA (0-10 -> 0-100) and Study Hours (0-16 -> 0-100) for side-by-side chart clarity
    labels = [
        "Attendance (%)",
        "Internal Marks",
        "Assignment Marks",
        "Prev GPA (x10)",
        "Study Hrs (Scaled)",
    ]

    def normalize_values(source: dict[str, float] | pd.Series) -> list[float]:
        return [
            float(source["attendance_percentage"]),
            float(source["internal_marks"]),
            float(source["assignment_marks"]),
            float(source["previous_gpa"]) * 10.0,
            min(float(source["study_hours_per_day"]) / 10.0 * 100.0, 100.0),
        ]

    student_vals = normalize_values(student_features)
    cohort_avg_vals = normalize_values(df[FEATURE_COLUMNS].mean())
    excellent_avg_vals = normalize_values(excellent_df[FEATURE_COLUMNS].mean())

    chart_df = pd.DataFrame(
        {
            "Metric": labels * 3,
            "Score (0-100 Scale)": student_vals + cohort_avg_vals + excellent_avg_vals,
            "Group": (
                ["This Student"] * len(labels)
                + ["Class Average"] * len(labels)
                + ["Excellent Tier Avg"] * len(labels)
            ),
        }
    )

    fig, ax = plt.subplots(figsize=(8, 4.4))
    sns.barplot(
        data=chart_df,
        x="Metric",
        y="Score (0-100 Scale)",
        hue="Group",
        palette=["#2563eb", "#94a3b8", "#16a34a"],
        ax=ax,
    )
    ax.set_ylim(0, 110)
    ax.set_xlabel("")
    ax.set_title("Student Profile vs. Class & Excellent Benchmarks", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="", loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


def plot_cohort_position(predicted_marks: float, student_name: str, df: pd.DataFrame) -> plt.Figure:
    """Plot the cohort final marks distribution with the student's predicted score marked."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(
        df[TARGET_COLUMN],
        bins=20,
        kde=True,
        color="#60a5fa",
        edgecolor="white",
        alpha=0.65,
        ax=ax,
    )

    # Category threshold lines
    for threshold, label in [(50, "Average (50)"), (70, "Good (70)"), (85, "Excellent (85)")]:
        ax.axvline(threshold, color="#64748b", linestyle=":", linewidth=1.2)
        ax.text(
            threshold + 0.8,
            ax.get_ylim()[1] * 0.90,
            label,
            fontsize=8.5,
            color="#475569",
        )

    ax.axvline(
        predicted_marks,
        color="#dc2626",
        linestyle="--",
        linewidth=2.5,
        label=f"{student_name}: {predicted_marks:.1f}",
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Final Marks (0 - 100)")
    ax.set_ylabel("Number of Students")
    ax.set_title("Predicted Score Position in Student Cohort", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    return fig


def render_custom_styles() -> None:
    """Apply clean, theme-friendly card styles for the dashboard."""
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
            margin-bottom: 1.2rem;
        }
        .prediction-card {
            padding: 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background-color: rgba(148, 163, 184, 0.08);
            margin-bottom: 1rem;
        }
        .tier-badge {
            display: inline-block;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-weight: 600;
            color: white;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_predictor_tab(model, df: pd.DataFrame) -> None:
    """Render the interactive prediction form, results, and visual breakdown."""
    col_form, col_result = st.columns([1.0, 1.35], gap="large")

    with col_form:
        st.subheader("Student Input Details")
        with st.form("student_input_form"):
            student_name = st.text_input(
                "Student Name",
                value="Aarav Sharma",
                placeholder="Enter full name (e.g., Priya Nair)",
                help="Enter the student's full name (2 to 80 characters).",
            )
            attendance_percentage = st.number_input(
                "Attendance Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=84.0,
                step=1.0,
                help="Percentage of classes attended (0 to 100).",
            )
            internal_marks = st.number_input(
                "Internal Marks (out of 100)",
                min_value=0.0,
                max_value=100.0,
                value=78.0,
                step=1.0,
                help="Average score across internal tests/mid-terms (0 to 100).",
            )
            assignment_marks = st.number_input(
                "Assignment Marks (out of 100)",
                min_value=0.0,
                max_value=100.0,
                value=82.0,
                step=1.0,
                help="Average score in coursework and assignments (0 to 100).",
            )
            previous_gpa = st.number_input(
                "Previous Semester GPA (0.0 - 10.0)",
                min_value=0.0,
                max_value=10.0,
                value=7.8,
                step=0.1,
                help="Previous semester Grade Point Average on a 10-point scale.",
            )
            study_hours_per_day = st.number_input(
                "Study Hours per Day",
                min_value=0.0,
                max_value=16.0,
                value=4.0,
                step=0.5,
                help="Average self-study hours per day (0 to 16).",
            )

            submitted = st.form_submit_button(
                "Predict Final Performance",
                type="primary",
                width="stretch",
            )

    with col_result:
        st.subheader("Prediction Results & Visual Breakdown")

        # Validate inputs on submit or show initial preview for default values
        is_valid, errors = validate_student_input(
            student_name=student_name,
            attendance_percentage=attendance_percentage,
            internal_marks=internal_marks,
            assignment_marks=assignment_marks,
            previous_gpa=previous_gpa,
            study_hours_per_day=study_hours_per_day,
        )

        if not is_valid:
            for err in errors:
                st.error(err)
            st.info("Fix the input issues above and submit the form to generate a prediction.")
            return

        student_features = {
            "attendance_percentage": float(attendance_percentage),
            "internal_marks": float(internal_marks),
            "assignment_marks": float(assignment_marks),
            "previous_gpa": float(previous_gpa),
            "study_hours_per_day": float(study_hours_per_day),
        }

        try:
            predicted_marks, category = predict_student_marks(model, student_features)
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected model error: {exc}")
            return

        badge_color = CATEGORY_COLORS.get(category, "#2563eb")
        percentile = float((df[TARGET_COLUMN] <= predicted_marks).mean() * 100.0)
        cohort_mean = float(df[TARGET_COLUMN].mean())
        delta_vs_avg = predicted_marks - cohort_mean

        if submitted:
            st.success(f"Prediction generated for **{student_name.strip()}**.")

        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <div style="font-size:0.9rem; opacity:0.8;">Student</div>
                        <div style="font-size:1.35rem; font-weight:700;">{student_name.strip()}</div>
                    </div>
                    <span class="tier-badge" style="background-color:{badge_color};">{category}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Expected Final Marks",
            f"{predicted_marks:.1f} / 100",
            f"{delta_vs_avg:+.1f} vs avg",
        )
        m2.metric("Performance Tier", category)
        m3.metric("Cohort Percentile", f"{percentile:.0f}th")

        with st.expander("Actionable Recommendations", expanded=True):
            for tip in generate_recommendations(student_features, predicted_marks):
                st.markdown(f"- {tip}")

        tab_bench, tab_dist = st.tabs(["Profile Comparison", "Cohort Position"])
        with tab_bench:
            fig_bench = plot_student_vs_benchmark(student_features, df)
            st.pyplot(fig_bench)
            plt.close(fig_bench)

        with tab_dist:
            fig_dist = plot_cohort_position(predicted_marks, student_name.strip(), df)
            st.pyplot(fig_dist)
            plt.close(fig_dist)


def render_analytics_tab(df: pd.DataFrame) -> None:
    """Render cohort-level student performance analytics and interactive exploration."""
    st.subheader("Student Performance Analytics")
    st.caption(
        "Explore patterns across the synthetic student cohort (`student_data.csv`) "
        "to understand which academic habits drive stronger final marks."
    )

    # Interactive filters
    filter_col1, filter_col2 = st.columns([1.2, 1.0])
    with filter_col1:
        selected_categories = st.multiselect(
            "Filter by Performance Category",
            options=CATEGORY_ORDER,
            default=CATEGORY_ORDER,
        )
    with filter_col2:
        min_attendance = st.slider(
            "Minimum Attendance (%)",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
        )

    filtered_df = df[
        (df["performance_category"].isin(selected_categories))
        & (df["attendance_percentage"] >= min_attendance)
    ].copy()

    if filtered_df.empty:
        st.warning("No student records match the current filter criteria. Broaden your filters.")
        return

    # KPI metrics row
    total_students = len(filtered_df)
    avg_marks = filtered_df[TARGET_COLUMN].mean()
    avg_attendance = filtered_df["attendance_percentage"].mean()
    excellent_pct = (filtered_df["performance_category"] == "Excellent").mean() * 100
    pass_rate = (filtered_df[TARGET_COLUMN] >= 50).mean() * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Students Shown", f"{total_students}")
    k2.metric("Average Final Marks", f"{avg_marks:.1f}")
    k3.metric("Avg Attendance", f"{avg_attendance:.1f}%")
    k4.metric("Pass Rate (>= 50)", f"{pass_rate:.1f}%")
    k5.metric("Excellent Tier", f"{excellent_pct:.1f}%")

    st.divider()

    # Row 1 of charts: Category breakdown + Correlation heatmap
    c1, c2 = st.columns(2, gap="large")

    with c1:
        fig_cat, ax_cat = plt.subplots(figsize=(6.5, 4.2))
        counts = (
            filtered_df["performance_category"]
            .value_counts()
            .reindex(CATEGORY_ORDER, fill_value=0)
        )
        colors = [CATEGORY_COLORS[cat] for cat in counts.index]
        bars = ax_cat.bar(counts.index, counts.values, color=colors, edgecolor="white")
        for bar in bars:
            height = bar.get_height()
            ax_cat.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        ax_cat.set_title("Students by Performance Category", fontsize=12, fontweight="bold")
        ax_cat.set_ylabel("Number of Students")
        ax_cat.tick_params(axis="x", rotation=12)
        fig_cat.tight_layout()
        st.pyplot(fig_cat)
        plt.close(fig_cat)

    with c2:
        fig_corr, ax_corr = plt.subplots(figsize=(6.5, 4.2))
        corr_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        corr_matrix = filtered_df[corr_cols].corr()
        short_labels = ["Attendance", "Internal", "Assignment", "Prev GPA", "Study Hrs", "Final Marks"]
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=short_labels,
            yticklabels=short_labels,
            square=False,
            ax=ax_corr,
        )
        ax_corr.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    # Row 2 of charts: Study hours scatter + Attendance vs Final Marks
    c3, c4 = st.columns(2, gap="large")

    with c3:
        fig_study, ax_study = plt.subplots(figsize=(6.5, 4.2))
        sns.scatterplot(
            data=filtered_df,
            x="study_hours_per_day",
            y=TARGET_COLUMN,
            hue="performance_category",
            hue_order=CATEGORY_ORDER,
            palette=CATEGORY_COLORS,
            alpha=0.8,
            ax=ax_study,
        )
        sns.regplot(
            data=filtered_df,
            x="study_hours_per_day",
            y=TARGET_COLUMN,
            scatter=False,
            color="#0f172a",
            line_kws={"linestyle": "--", "linewidth": 1.5},
            ax=ax_study,
        )
        ax_study.set_title("Study Hours per Day vs. Final Marks", fontsize=12, fontweight="bold")
        ax_study.set_xlabel("Study Hours per Day")
        ax_study.set_ylabel("Final Marks")
        ax_study.legend(title="Category", fontsize=8)
        fig_study.tight_layout()
        st.pyplot(fig_study)
        plt.close(fig_study)

    with c4:
        fig_att, ax_att = plt.subplots(figsize=(6.5, 4.2))
        sns.boxplot(
            data=filtered_df,
            x="performance_category",
            y="attendance_percentage",
            order=CATEGORY_ORDER,
            hue="performance_category",
            palette=CATEGORY_COLORS,
            legend=False,
            ax=ax_att,
        )
        ax_att.set_title("Attendance Distribution by Category", fontsize=12, fontweight="bold")
        ax_att.set_xlabel("")
        ax_att.set_ylabel("Attendance (%)")
        ax_att.tick_params(axis="x", rotation=12)
        fig_att.tight_layout()
        st.pyplot(fig_att)
        plt.close(fig_att)

    st.subheader("Student Dataset Preview")
    display_cols = [
        col for col in ["student_id", "student_name"] if col in filtered_df.columns
    ] + FEATURE_COLUMNS + [TARGET_COLUMN, "performance_category"]
    st.dataframe(
        filtered_df[display_cols].sort_values(by=TARGET_COLUMN, ascending=False),
        width="stretch",
        hide_index=True,
    )


def render_model_tab(model, df: pd.DataFrame) -> None:
    """Render honest model evaluation metrics using the held-out test split only."""
    st.subheader("Model Evaluation & Diagnostics (Held-Out Test Split)")
    st.caption(
        f"Evaluated strictly on the {int(TEST_SIZE * 100)}% held-out test split "
        f"(random_state={RANDOM_STATE}) that was never used during model training."
    )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    y_pred = np.clip(model.predict(X_test), 0.0, 100.0)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    regressor_name = type(model.named_steps["regressor"]).__name__ if hasattr(model, "named_steps") else type(model).__name__

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", regressor_name)
    m2.metric("Test R² Score", f"{r2:.4f}")
    m3.metric("Test MAE", f"{mae:.2f} marks")
    m4.metric("Test RMSE", f"{rmse:.2f} marks")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig_avp, ax_avp = plt.subplots(figsize=(6.5, 4.2))
        ax_avp.scatter(y_test, y_pred, alpha=0.75, color="#2563eb", edgecolor="white")
        min_val = min(float(y_test.min()), float(y_pred.min())) - 3
        max_val = max(float(y_test.max()), float(y_pred.max())) + 3
        ax_avp.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.6, label="Ideal (y = x)")
        ax_avp.set_title("Actual vs. Predicted Final Marks (Test Set)", fontsize=12, fontweight="bold")
        ax_avp.set_xlabel("Actual Final Marks")
        ax_avp.set_ylabel("Predicted Final Marks")
        ax_avp.legend()
        fig_avp.tight_layout()
        st.pyplot(fig_avp)
        plt.close(fig_avp)

    with c2:
        residuals = y_test - y_pred
        fig_res, ax_res = plt.subplots(figsize=(6.5, 4.2))
        sns.histplot(residuals, bins=15, kde=True, color="#10b981", ax=ax_res)
        ax_res.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5)
        ax_res.set_title("Prediction Residuals (Actual - Predicted)", fontsize=12, fontweight="bold")
        ax_res.set_xlabel("Residual Error (Marks)")
        ax_res.set_ylabel("Count")
        fig_res.tight_layout()
        st.pyplot(fig_res)
        plt.close(fig_res)

    st.info(
        "**Performance Categorization Rules:** "
        "Excellent (≥ 85) · Good (70 – 84.99) · Average (50 – 69.99) · Needs Improvement (< 50)"
    )


def main() -> None:
    st.set_page_config(
        page_title="AI Student Performance Predictor",
        page_icon="🎓",
        layout="wide",
    )
    render_custom_styles()

    st.markdown(
        """
        <div class="hero-box">
            <h1 style="margin:0; font-size:2rem;">🎓 AI Student Performance Predictor</h1>
            <p style="margin:0.35rem 0 0 0; opacity:0.88;">
                Predict expected final exam marks, classify academic standing, and analyze student cohort performance using Machine Learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_trained_model(MODEL_PATH)
        df = load_student_data(DATA_PATH)
    except FileNotFoundError as exc:
        st.error(f"Missing required project file: {exc}")
        st.code("python train_model.py", language="bash")
        st.stop()
    except Exception as exc:
        st.error(f"Unable to initialize dashboard: {exc}")
        st.stop()

    with st.sidebar:
        st.header("About This Project")
        st.write(
            "This dashboard uses a Scikit-learn regression `Pipeline` "
            "(`StandardScaler` + Regressor) trained on an 80/20 split of `student_data.csv`."
        )
        st.markdown("**Performance Tiers**")
        st.markdown(
            "- **Excellent**: ≥ 85\n"
            "- **Good**: 70 – 84.9\n"
            "- **Average**: 50 – 69.9\n"
            "- **Needs Improvement**: < 50"
        )
        st.divider()
        st.caption(f"Dataset size: {len(df)} student records")

    tab_predict, tab_analytics, tab_model = st.tabs(
        [
            "🎯 Predict Student Performance",
            "📊 Student Performance Analytics",
            "🤖 Model Evaluation",
        ]
    )

    with tab_predict:
        render_predictor_tab(model, df)

    with tab_analytics:
        render_analytics_tab(df)

    with tab_model:
        render_model_tab(model, df)


if __name__ == "__main__":
    main()
