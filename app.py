import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="AI Waste System", layout="wide")

# -------------------- TITLE --------------------
st.markdown("<h1 style='text-align: center; color: green;'>AI Waste Management System</h1>", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
st.sidebar.title("Settings")
mode = st.sidebar.selectbox("Select Mode", ["Prediction", "Dataset"])


# -------------------- LOAD DATA --------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("waste_data.csv")


raw_df = load_data()

# Keep a separate encoded frame for ML so dataset preview stays readable.
train_df = raw_df.copy()

# -------------------- ENCODING --------------------
le_location = LabelEncoder()
train_df["location"] = le_location.fit_transform(train_df["location"])

le_waste = LabelEncoder()
train_df["waste_type"] = le_waste.fit_transform(train_df["waste_type"])

# -------------------- MODEL TRAINING --------------------
X = train_df[["location", "weight", "moisture"]]
y = train_df["waste_type"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


def smart_recommend(weight: float, moisture: float, waste: str) -> str:
    if moisture > 65:
        return "High moisture -> Compost recommended"
    if waste == "plastic":
        return "Send to recycling plant"
    if waste == "metal":
        return "Send to scrap center"
    if waste == "paper":
        return "Paper recycling"
    return "General waste processing"


def smart_insight_messages(weight: float, moisture: float) -> tuple[str, str]:
    if moisture > 70:
        moisture_msg = "Wet waste alert: High moisture means it is likely compost-friendly."
    else:
        moisture_msg = "Moisture looks balanced: This batch is easier to sort and process."

    if weight > 5:
        weight_msg = "Bulk load detected: Treat this as industrial-scale handling."
    else:
        weight_msg = "Light load: Ideal for quick local collection and sorting."

    return moisture_msg, weight_msg


# -------------------- MODE 1: PREDICTION --------------------
if mode == "Prediction":
    st.subheader("Enter Waste Details")

    location_options = sorted(raw_df["location"].dropna().unique().tolist())
    if not location_options:
        st.error("No location values found in dataset.")
        st.stop()

    col1, col2, col3 = st.columns(3)

    with col1:
        location = st.selectbox("Location", location_options)

    with col2:
        weight = st.slider("Weight (kg)", 0.1, 10.0, 2.0)

    with col3:
        moisture = st.slider("Moisture (%)", 10.0, 100.0, 50.0)

    location_encoded = le_location.transform([location])[0]

    sample = pd.DataFrame(
        {
            "location": [location_encoded],
            "weight": [weight],
            "moisture": [moisture],
        }
    )

    prediction = model.predict(sample)
    result = le_waste.inverse_transform(prediction)[0]

    st.success(f"Predicted Waste Type: {result.upper()}")
    st.info(f"Recommendation: {smart_recommend(weight, moisture, result)}")

    st.subheader("Smart Insights")
    moisture_insight, weight_insight = smart_insight_messages(weight, moisture)

    if moisture > 70:
        st.warning(moisture_insight)
    else:
        st.success(moisture_insight)

    if weight > 5:
        st.info(weight_insight)
    else:
        st.success(weight_insight)

# -------------------- MODE 2: DATASET --------------------
elif mode == "Dataset":
    st.subheader("Dataset Preview")
    st.dataframe(raw_df)

    st.subheader("Basic Statistics")
    st.write(raw_df.describe(include="all"))

    if st.checkbox("Show Raw Data"):
        st.write(raw_df.head())
