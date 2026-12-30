import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Pass / Fail Predictor",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# LOAD MODEL & SCALER
# ============================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "student_pass_fail_model.keras"
    )

    scaler = joblib.load(
        "scaler.pkl"
    )

    return model, scaler


model, scaler = load_model()


# ============================================================
# HEADER
# ============================================================

st.title("🎓 Student Pass / Fail Predictor")

st.markdown(
    """
    ### 🧠 Deep Learning Based Prediction System

    Enter the student's academic details below and the
    neural network will predict whether the student is
    likely to **PASS** or **FAIL**.
    """
)

st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("📝 Enter Student Details")


col1, col2, col3 = st.columns(3)


with col1:

    study_hours = st.number_input(
        "📚 Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.5
    )


with col2:

    attendance = st.number_input(
        "📅 Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=85.0,
        step=1.0
    )


with col3:

    previous_marks = st.number_input(
        "📊 Previous Marks",
        min_value=0.0,
        max_value=100.0,
        value=72.0,
        step=1.0
    )


st.write("")


# ============================================================
# PREDICTION BUTTON
# ============================================================

if st.button(
    "🔮 Predict Result",
    use_container_width=True
):

    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    new_student = pd.DataFrame(
        [[
            study_hours,
            attendance,
            previous_marks
        ]],
        columns=[
            "Study_Hours",
            "Attendance",
            "Previous_Marks"
        ]
    )


    # --------------------------------------------------------
    # Scaling
    # --------------------------------------------------------

    new_student_scaled = scaler.transform(
        new_student
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probability = model.predict(
        new_student_scaled,
        verbose=0
    )[0][0]


    pass_probability = probability * 100
    fail_probability = (1 - probability) * 100


    st.divider()

    st.subheader("📊 Prediction Result")


    # ========================================================
    # PASS / FAIL
    # ========================================================

    if probability >= 0.5:

        st.success(
            "🎉 PREDICTION: PASS"
        )

    else:

        st.error(
            "⚠️ PREDICTION: FAIL"
        )


    # ========================================================
    # PROBABILITY
    # ========================================================

    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "✅ Pass Probability",
            f"{pass_probability:.2f}%"
        )


    with col2:

        st.metric(
            "❌ Fail Probability",
            f"{fail_probability:.2f}%"
        )


    # ========================================================
    # PROGRESS BAR
    # ========================================================

    st.write("### Confidence")

    st.progress(
        float(probability)
    )


    # ========================================================
    # STUDENT SUMMARY
    # ========================================================

    st.divider()

    st.subheader("👨‍🎓 Student Summary")


    summary_col1, summary_col2, summary_col3 = st.columns(3)


    with summary_col1:

        st.info(
            f"📚 Study Hours\n\n"
            f"**{study_hours} hours**"
        )


    with summary_col2:

        st.info(
            f"📅 Attendance\n\n"
            f"**{attendance}%**"
        )


    with summary_col3:

        st.info(
            f"📊 Previous Marks\n\n"
            f"**{previous_marks}%**"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🤖 Powered by TensorFlow Deep Learning | "
    "Student Performance Prediction System"
)