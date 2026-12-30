
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SoilSense",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# -----------------------------------
# CATEGORY FUNCTIONS
# -----------------------------------

def get_oc_category(value):

    if value < 0.24:
        return "VL"
    elif value <= 0.50:
        return "L"
    elif value <= 0.75:
        return "M"
    elif value <= 1.00:
        return "H"
    else:
        return "VH"


def get_ph_category(value):

    if 4.70 <= value <= 5.50:
        return "Highly Acidic"
    elif 5.60 <= value <= 6.50:
        return "Moderately acidic"
    elif 6.60 <= value <= 6.90:
        return "Slightly acidic"
    elif value == 7.00:
        return "Neutral"
    elif 7.01 <= value <= 8.50:
        return "Moderately Alkaline"
    elif 8.51 <= value <= 9.57:
        return "Strongly Alkaline"
    else:
        return None


def get_nutrient_status(category):

    if category in ["VL", "L"]:
        return "Low"
    elif category == "M":
        return "Medium"
    elif category in ["H", "VH"]:
        return "High"
    else:
        return "Unknown"


# -----------------------------------
# LOAD TRAINED MODELS
# -----------------------------------

@st.cache_resource
def load_models():

    f1 = joblib.load(BASE_DIR / "f1_model.pkl")
    f2 = joblib.load(BASE_DIR / "f2_model.pkl")

    mlb_f1 = joblib.load(BASE_DIR / "f1_label_encoder.pkl")
    mlb_f2 = joblib.load(BASE_DIR / "f2_label_encoder.pkl")

    return f1, f2, mlb_f1, mlb_f2


try:

    f1_model, f2_model, mlb_f1, mlb_f2 = load_models()
    models_loaded = True

except Exception as e:

    models_loaded = False
    st.error(f"Model loading error: {e}")


# -----------------------------------
# APPLICATION TITLE
# -----------------------------------

st.title("🌱 SoilSense")

st.subheader(
    "Soil Quality Analysis & Fertilizer Prediction"
)

st.write(
    "Enter your soil parameters to analyze soil categories "
    "and predict fertilizer combinations using Machine Learning."
)

if models_loaded:
    st.success("F1 and F2 Machine Learning models loaded successfully!")

st.divider()


# -----------------------------------
# OPTIONAL FILE UPLOAD
# -----------------------------------

st.header("📁 Upload Soil Dataset (Optional)")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            uploaded_data = pd.read_csv(uploaded_file)
        else:
            uploaded_data = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.write("Dataset Shape:", uploaded_data.shape)

        st.dataframe(
            uploaded_data.head(10),
            use_container_width=True
        )

    except Exception as e:

        st.error(f"File reading error: {e}")


st.divider()


# -----------------------------------
# SOIL INPUT SECTION
# -----------------------------------

st.header("🌿 Enter Soil Parameters")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Basic Soil Parameters")

    ph = st.number_input(
        "Soil pH",
        min_value=4.70,
        max_value=9.57,
        value=7.00,
        step=0.01
    )

    oc = st.number_input(
        "Organic Carbon (OC)",
        min_value=0.09,
        max_value=2.10,
        value=0.48,
        step=0.01
    )

    nitrogen = st.number_input(
        "Nitrogen (N)",
        min_value=2.55,
        max_value=1423.80,
        value=338.17,
        step=0.01
    )


with col2:

    st.subheader("Automatic Categories")

    ph_category = get_ph_category(ph)
    oc_category = get_oc_category(oc)

    if ph_category is not None:
        st.info(f"pH Category: {ph_category}")
    else:
        st.error("Unsupported pH category.")

    st.info(f"OC Category: {oc_category}")

    n_category = st.selectbox(
        "Nitrogen Category (N.1)",
        ["VL", "L", "M", "H", "VH"],
        index=2
    )


with col3:

    st.subheader("Macronutrients")

    p = st.selectbox(
        "Phosphorus (P)",
        ["VL", "L", "M", "H", "VH"],
        index=2
    )

    k = st.selectbox(
        "Potassium (K)",
        ["VL", "L", "M", "H", "VH"],
        index=2
    )

    s = st.selectbox(
        "Sulphur (S)",
        ["L", "M", "H"],
        index=1
    )


col4, col5 = st.columns(2)

with col4:

    st.subheader("Micronutrients")

    zn = st.selectbox("Zinc (Zn)", ["L", "M", "H"], index=1)
    b = st.selectbox("Boron (B)", ["L", "M", "H"], index=1)
    fe = st.selectbox("Iron (Fe)", ["L", "M", "H"], index=1)


with col5:

    st.subheader("Other Nutrients")

    mn = st.selectbox("Manganese (Mn)", ["L", "M", "H"], index=1)
    cu = st.selectbox("Copper (Cu)", ["L", "M", "H"], index=1)


st.divider()


# -----------------------------------
# PREDICTION
# -----------------------------------

if st.button(
    "🌱 Predict Soil & Fertilizer Status",
    type="primary",
    use_container_width=True
):

    if not models_loaded:

        st.error("Please check your saved model files.")

    elif ph_category is None:

        st.error("Please enter a supported pH value.")

    else:

        try:

            # -----------------------------------
            # PREPARE INPUT DATA
            # -----------------------------------

            input_data = pd.DataFrame([{
                "Ph": ph,
                "Ph.1": ph_category,
                "OC": oc,
                "OC.1": oc_category,
                "N": nitrogen,
                "N.1": n_category,
                "P": p,
                "K": k,
                "S": s,
                "Zn": zn,
                "B": b,
                "Fe": fe,
                "Mn": mn,
                "Cu": cu
            }])

            # -----------------------------------
            # FERTILIZER PREDICTIONS
            # -----------------------------------

            f1_prediction = f1_model.predict(input_data)
            f2_prediction = f2_model.predict(input_data)

            f1_result = mlb_f1.inverse_transform(f1_prediction)[0]
            f2_result = mlb_f2.inverse_transform(f2_prediction)[0]

            # -----------------------------------
            # FERTILIZER MEANINGS
            # -----------------------------------

            f1_meanings = {
                "USP": "Urea Super Phosphate",
                "USM": "Urea Super Phosphate Mixture",
                "UP": "Urea Potash"
            }

            f2_meanings = {
                "NUP": "Nitrogen Urea Potash",
                "DUP": "DAP Urea Potash",
                "NSP": "Nitrogen Single Super Phosphate",
                "NU": "Nitrogen Urea",
                "NS": "Nitrogen Sulphur",
                "NP": "Nitrogen Phosphate"
            }

            # -----------------------------------
            # FERTILIZER RESULTS
            # -----------------------------------

            st.divider()

            st.header("🌿 Fertilizer Recommendation")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.subheader("F1 Combination")

                if len(f1_result) > 0:

                    for code in f1_result:

                        st.success(f"🌱 {code}")

                        if code in f1_meanings:
                            st.caption(f1_meanings[code])

                else:

                    st.info("No F1 combination predicted.")

            with result_col2:

                st.subheader("F2 Combination")

                if len(f2_result) > 0:

                    for code in f2_result:

                        st.success(f"🌱 {code}")

                        if code in f2_meanings:
                            st.caption(f2_meanings[code])

                else:

                    st.info("No F2 combination predicted.")

            # -----------------------------------
            # SOIL INPUT SUMMARY
            # -----------------------------------

            st.divider()

            st.header("📋 Soil Input Summary")

            st.dataframe(
                input_data,
                hide_index=True,
                use_container_width=True
            )

            # -----------------------------------
            # SOIL ANALYSIS SUMMARY
            # -----------------------------------

            st.divider()

            st.header("🔍 Soil Analysis Summary")

            summary_col1, summary_col2 = st.columns(2)

            with summary_col1:

                st.subheader("Basic Soil Analysis")

                st.write(f"**pH Value:** {ph}")
                st.write(f"**pH Status:** {ph_category}")

                st.write(f"**Organic Carbon:** {oc}")
                st.write(
                    f"**OC Status:** {get_nutrient_status(oc_category)}"
                )

                st.write(f"**Nitrogen:** {nitrogen}")
                st.write(
                    f"**Nitrogen Status:** {get_nutrient_status(n_category)}"
                )

            with summary_col2:

                st.subheader("Nutrient Analysis")

                nutrient_data = {
                    "Phosphorus (P)": p,
                    "Potassium (K)": k,
                    "Sulphur (S)": s,
                    "Zinc (Zn)": zn,
                    "Boron (B)": b,
                    "Iron (Fe)": fe,
                    "Manganese (Mn)": mn,
                    "Copper (Cu)": cu
                }

                for nutrient, category in nutrient_data.items():

                    status = get_nutrient_status(category)

                    st.write(
                        f"**{nutrient}:** {category} - {status}"
                    )

            # -----------------------------------
            # SOIL DEFICIENCY SUMMARY
            # -----------------------------------

            st.divider()

            st.subheader("🌱 Soil Nutrient Status")

            all_categories = {
                "Organic Carbon": oc_category,
                "Nitrogen": n_category,
                "Phosphorus": p,
                "Potassium": k,
                "Sulphur": s,
                "Zinc": zn,
                "Boron": b,
                "Iron": fe,
                "Manganese": mn,
                "Copper": cu
            }

            low_nutrients = [
                nutrient
                for nutrient, category in all_categories.items()
                if category in ["VL", "L"]
            ]

            if low_nutrients:

                st.warning(
                    "Low nutrient categories detected: "
                    + ", ".join(low_nutrients)
                )

            else:

                st.success("No low nutrient categories detected.")

            # -----------------------------------
            # DISCLAIMER
            # -----------------------------------

            st.warning(
                "Soil status is based on the dataset's nutrient "
                "categories. Fertilizer predictions are based on "
                "historical dataset patterns and have not been "
                "independently validated as agricultural recommendations. "
                "Consult an agricultural expert before applying fertilizers."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")
