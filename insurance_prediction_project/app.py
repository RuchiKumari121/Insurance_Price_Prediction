import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Insurance Price Predictor", page_icon="💰", layout="centered")

@st.cache_resource
def train_model():
    # Keep insurance.csv in the same folder as this app.py file.
    df = pd.read_csv("insurance.csv")

    required_columns = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"insurance.csv is missing these columns: {missing}")

    df = df[required_columns].drop_duplicates().dropna()

    X = df[["age", "sex", "bmi", "children", "smoker", "region"]]
    y = df["charges"]

    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("regression", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "rows": len(df),
    }
    return model, metrics

st.title("💰 Medical Insurance Price Predictor")
st.write("Enter the details below to estimate the medical insurance charges.")

try:
    model, metrics = train_model()
except Exception as error:
    st.error(f"Could not train the model: {error}")
    st.info("Check that insurance.csv is in the same folder as app.py and contains the expected columns.")
    st.stop()

with st.form("insurance_form"):
    st.subheader("Your details")

    age = st.slider("Age", min_value=18, max_value=100, value=30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)
    smoker = st.selectbox("Do you smoke?", ["no", "yes"])
    region = st.selectbox(
        "Region",
        ["southwest", "southeast", "northwest", "northeast"]
    )

    submitted = st.form_submit_button("Predict Insurance Price", type="primary")

if submitted:
    user_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])

    predicted_charges = float(model.predict(user_data)[0])
    st.success("Prediction completed!")
    st.metric("Estimated insurance charges", f"${max(0, predicted_charges):,.2f}")

with st.expander("Model information"):
    st.write("**Algorithm:** Linear Regression")
    st.write(f"**Training dataset rows:** {metrics['rows']:,}")
    st.write(f"**Test R² score:** {metrics['r2']:.3f}")
    st.write(f"**Test MAE:** ${metrics['mae']:,.2f}")
    st.caption("R² and MAE are measured on a held-out test split.")
