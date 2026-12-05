
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="🏠",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


try:
    model = load_model()

except FileNotFoundError:
    st.error(
        "Model not found. Please run train_model.py first."
    )
    st.stop()


st.title("🏠 California Housing Price Prediction")

st.write(
    "Enter housing information below to predict "
    "the median house value using Decision Tree Regression."
)

st.divider()


st.subheader("Enter Housing Information")

col1, col2 = st.columns(2)


with col1:

    med_inc = st.number_input(
        "Median Income",
        min_value=0.0,
        value=3.5,
        step=0.1
    )

    house_age = st.number_input(
        "House Age",
        min_value=0.0,
        value=25.0,
        step=1.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.0,
        value=1.0,
        step=0.1
    )


with col2:

    population = st.number_input(
        "Population",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=0.0,
        value=3.0,
        step=0.1
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=42.0,
        value=34.05,
        step=0.01
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-114.0,
        value=-118.25,
        step=0.01
    )


if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame(
        [[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]],

        columns=[
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    )

    prediction = model.predict(input_data)

    predicted_price = prediction[0] * 100000

    st.divider()

    st.success("Prediction completed successfully!")

    st.subheader("Predicted Median House Value")

    st.metric(
        label="Estimated House Value",
        value=f"${predicted_price:,.2f}"
    )

    st.caption(
        "This is an educational prediction based on "
        "the California Housing dataset, not a current "
        "real-estate valuation."
    )


st.divider()

st.subheader("About This Project")

st.write(
    """
    This application uses a Decision Tree Regression
    model trained on the California Housing dataset.

    Model development includes:

    - Data preprocessing using Scikit-learn pipelines
    - Five-fold cross-validation
    - Hyperparameter tuning using GridSearchCV
    - Evaluation using MSE, RMSE, MAE and R2
    - Model persistence using Joblib
    """
)
