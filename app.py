import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")

# Page configuration
st.set_page_config(
    page_title="HomeValue | House Price Predictor",
    page_icon="🏡",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #F4F6FA;
}

/* Main heading */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #102A43;
    text-align: center;
}

/* Subtitle */
.subtitle {
    color: #334E68;
    text-align: center;
    font-size: 17px;
    font-weight: 500;
}
h3 {
    color: #172554 !important;
    font-weight: 800 !important;
    border-left: 4px solid #3B82F6;
    padding-left: 10px;
}

/* Normal text and labels */
.stMarkdown p,
.stMarkdown li {
    color: #243B53 !important;
}

label, .stNumberInput label {
    color: #102A43 !important;
    font-weight: 600 !important;
}
/* Input boxes */
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #102A43 !important;
    font-weight: 600 !important;
    border: 1px solid #AAB8C5 !important;
}

/* Predict button */
.stButton button {
    background-color: #193B63 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
}

/* Button hover */
.stButton button:hover {
    background-color: #102A43 !important;
    color: #FFFFFF !important;
}

/* Input placeholder and entered values */
.stNumberInput input::placeholder {
    color: #64748B !important;
}

/* Result card */
.result-box {
    background-color: #DCEBFA;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #9BBDE0;
}

.result-box h2 {
    color: #102A43 !important;
    font-size: 32px;
}

.result-box p {
    color: #243B53 !important;
}
</style>
""", unsafe_allow_html=True)

# Heading
st.markdown(
    '<div class="main-title">🏡 HomeValue</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">A simple machine learning based house value estimator</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

st.subheader("Enter Property Details")
st.write("Fill in the information below to estimate the median house value.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input("Median Income", min_value=0.0, value=3.5)
    house_age = st.number_input("House Age", min_value=0.0, value=20.0)
    ave_rooms = st.number_input("Average Rooms", min_value=0.0, value=5.0)
    ave_bedrms = st.number_input("Average Bedrooms", min_value=0.0, value=1.0)

with col2:
    population = st.number_input("Population", min_value=0.0, value=1000.0)
    ave_occup = st.number_input("Average Occupancy", min_value=0.0, value=3.0)
    latitude = st.number_input("Latitude", value=34.0)
    longitude = st.number_input("Longitude", value=-118.0)

st.write("")

if st.button("Estimate House Value", use_container_width=True):

    input_data = pd.DataFrame([[
        med_inc, house_age, ave_rooms, ave_bedrms,
        population, ave_occup, latitude, longitude
    ]], columns=[
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ])

    prediction = model.predict(input_data)[0]
    price = prediction * 100000

    st.markdown("### Your Prediction")

    st.markdown(
        f'<div class="result-box">'
        f'<h2 style="color:#19345c;">${price:,.2f}</h2>'
        f'<p style="color:#475569;">Estimated Median House Value</p>'
        f'</div>',
        unsafe_allow_html=True
    )

    st.caption("Prediction generated using your trained Linear Regression model.")

st.divider()

st.markdown("**About this project**")
st.write(
    "This application uses Linear Regression and the California Housing "
    "dataset to estimate median housing values based on eight input features."
)

st.caption(
    "Educational project only. This estimates area-level median housing "
    "values, not the actual selling price of an individual property."
)