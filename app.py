# ==========================================================
# Import Libraries
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================================
# Streamlit Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Income Prediction",
    page_icon="💰",
    layout="wide"
)


# ==========================================================
# Load Saved Model & Preprocessing Objects
# ==========================================================

model = joblib.load("models/income_xgb_model.pkl")
pt = joblib.load("models/income_power_transformer.pkl")
country_freq_map = joblib.load("models/income_country_freq_map.pkl")
model_columns = joblib.load("models/income_model_columns.pkl")

 
# ==========================================================
# Banner Image
# ==========================================================
 
st.image("assets/income_banner.png", use_container_width=True)
 

# ==========================================================
# Application Title
# ==========================================================

st.markdown("""
## 
Predict whether an individual's annual income is **<=50K** or **>50K**
using Machine Learning based on demographic and employment indicators.
""")

st.info(
    "📌 Fill in the details below and click **Predict Income**."
)

st.divider()

# ==========================================================
# Reference Lists (must match the categories seen during training)
# ==========================================================

WORKCLASS_OPTIONS = [
    "Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
    "Local-gov", "State-gov", "Without-pay", "Never-worked", "Unknown"
]

MARITAL_STATUS_OPTIONS = [
    "Married-civ-spouse", "Divorced", "Never-married", "Separated",
    "Widowed", "Married-spouse-absent", "Married-AF-spouse"
]

OCCUPATION_OPTIONS = [
    "Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical",
    "Sales", "Other-service", "Machine-op-inspct", "Transport-moving",
    "Handlers-cleaners", "Farming-fishing", "Tech-support",
    "Protective-serv", "Priv-house-serv", "Armed-Forces", "Unknown"
]

RELATIONSHIP_OPTIONS = [
    "Husband", "Not-in-family", "Own-child", "Unmarried",
    "Wife", "Other-relative"
]

RACE_OPTIONS = [
    "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"
]

# Education level -> Education-Num mapping (matches the original dataset's encoding)
EDUCATION_NUM_MAP = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5,
    "10th": 6, "11th": 7, "12th": 8, "HS-grad": 9, "Some-college": 10,
    "Assoc-voc": 11, "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14,
    "Prof-school": 15, "Doctorate": 16
}

# Country list shown in the form — sourced from the saved frequency map,
# so only countries actually seen during training are offered
COUNTRY_OPTIONS = sorted(country_freq_map.index.tolist())

# ==========================================================
# Prediction Form
# ==========================================================

with st.form("prediction_form"):

    st.subheader("📝 Enter Details")

    col1, col2 = st.columns(2)

    # ---------------- LEFT COLUMN ---------------- #

    with col1:

        st.markdown("### 🌍 General Information")

        age = st.slider("Age", 17, 90, 35)

        sex = st.selectbox("Sex", ["Male", "Female"])

        race = st.selectbox("Race", RACE_OPTIONS)

        native_country = st.selectbox(
            "Native Country", COUNTRY_OPTIONS,
            index=COUNTRY_OPTIONS.index("United-States") if "United-States" in COUNTRY_OPTIONS else 0
        )

        st.markdown("### 🎓 Education & Work")

        education_level = st.selectbox("Education Level", list(EDUCATION_NUM_MAP.keys()), index=8)

        workclass = st.selectbox("Workclass", WORKCLASS_OPTIONS)

        occupation = st.selectbox("Occupation", OCCUPATION_OPTIONS)

        hours_per_week = st.slider("Hours Per Week", 1, 99, 40)

    # ---------------- RIGHT COLUMN ---------------- #

    with col2:

        st.markdown("### 👪 Family")

        marital_status = st.selectbox("Marital Status", MARITAL_STATUS_OPTIONS)

        relationship = st.selectbox("Relationship", RELATIONSHIP_OPTIONS)

        st.markdown("### 💵 Financial")

        capital_gain = st.number_input(
            "Capital Gain ($)", min_value=0.0, value=0.0, step=100.0
        )

        capital_loss = st.number_input(
            "Capital Loss ($)", min_value=0.0, value=0.0, step=100.0
        )

    st.markdown("---")

    predict = st.form_submit_button(
        "🚀 Predict Income",
        use_container_width=True
    )

# ==========================================================
# Prediction Logic
# ==========================================================

if predict:

    # ----------------------------------------------------
    # 1. Encode Sex (binary, matches training: Male=0, Female=1)
    # ----------------------------------------------------

    sex_encoded = 0 if sex == "Male" else 1

    # ----------------------------------------------------
    # 2. Convert Education Level -> Education-Num
    # ----------------------------------------------------

    education_num = EDUCATION_NUM_MAP[education_level]

    # ----------------------------------------------------
    # 3. Power Transform Capital-Gain / Capital-Loss
    #    (pt was fit ONLY on these 2 columns during training —
    #    must only ever be applied to these 2 columns here)
    # ----------------------------------------------------

    capital_df = pd.DataFrame({
        "Capital-Gain": [capital_gain],
        "Capital-Loss": [capital_loss]
    })
    capital_transformed = pt.transform(capital_df)
    capital_gain_t = capital_transformed[0, 0]
    capital_loss_t = capital_transformed[0, 1]

    # ----------------------------------------------------
    # 4. Frequency-encode Native-Country
    #    Falls back to the smallest known frequency for any
    #    country that (in theory) wasn't in the training data
    # ----------------------------------------------------

    native_country_freq = country_freq_map.get(
        native_country, country_freq_map.min()
    )

    # ----------------------------------------------------
    # 5. Build the raw single-row input, then one-hot encode
    #    the nominal columns exactly as done during training
    # ----------------------------------------------------

    input_df = pd.DataFrame({
        "Age": [age],
        "Education-Num": [education_num],
        "Sex": [sex_encoded],
        "Capital-Gain": [capital_gain_t],
        "Capital-Loss": [capital_loss_t],
        "Hours-Per-Week": [hours_per_week],
        "Native-Country": [native_country_freq],
        "Workclass": [workclass],
        "Marital-Status": [marital_status],
        "Occupation": [occupation],
        "Relationship": [relationship],
        "Race": [race]
    })

    nominal_cols = ["Workclass", "Marital-Status", "Occupation", "Relationship", "Race"]
    input_df = pd.get_dummies(input_df, columns=nominal_cols)

    # ----------------------------------------------------
    # 6. Reindex to match the exact columns/order the model
    #    was trained on. This is CRITICAL — a single-row form
    #    submission only ever produces one dummy column per
    #    nominal feature, never the full set seen in training.
    #    Missing columns are filled with 0.
    # ----------------------------------------------------

    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # ----------------------------------------------------
    # 7. Prediction
    # ----------------------------------------------------

    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]
 
    result_label = ">50K" if prediction == 1 else "<=50K"
    confidence = prediction_proba[prediction] * 100
    box_color = "#1a8a72" if prediction == 1 else "#aaa30e"
 
    st.markdown(
        f"""
        <div style="
            background-color: {box_color};
            padding: 14px;
            border-radius: 10px;
            text-align: center;
            width: 260px;
            margin: 10px auto 20px auto;
        ">
            <div style="color: white; font-size: 13px; font-weight: 500; opacity: 0.9;">
                Predicted Income Bracket
            </div>
            <div style="color: white; font-size: 26px; font-weight: 800; margin-top: 4px;">
                {result_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.success("Prediction Completed Successfully!")

    st.divider()

    st.subheader("📊 Prediction Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Confidence (%)", "Age", "Sex", "Race", "Native Country", "Education Level",
            "Workclass", "Occupation", "Hours Per Week",
            "Marital Status", "Relationship", "Capital Gain", "Capital Loss"
        ],
        "Value": [
            f"{confidence:.2f}%", age, sex, race, native_country, education_level,
            workclass, occupation, hours_per_week,
            marital_status, relationship, capital_gain, capital_loss
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

with st.expander("🤖 Model Information"):

    st.write("""
    **Model Used**

    ✅ XGBoost Classifier (Hyperparameter Tuned)

    **Preprocessing**

    • One-Hot Encoding (nominal categorical features)

    • Frequency Encoding (Native Country)

    • Power Transformation (Capital Gain, Capital Loss)

    **Target Variable**

    • Income (<=50K / >50K)

    **Deployment**

    • Streamlit
    """)

    st.markdown("---")

st.caption(
    "Income Prediction using Machine Learning"
)
