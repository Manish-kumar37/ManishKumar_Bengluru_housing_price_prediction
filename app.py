import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏠",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def main() -> None:
    st.title("Bengaluru House Price Predictor")
    st.caption("Estimate residential property prices (in Lakhs INR) from Bengaluru listing features.")

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Model artifacts not found. Run `python train.py` first to train the model.")
        st.stop()

    model = load_model()
    meta = load_metadata()
    defaults = meta["defaults"]
    ranges = meta["ranges"]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            location = st.selectbox("Location", options=meta["locations"])
            bhk = st.number_input(
                "BHK (Bedrooms)",
                min_value=int(ranges["bhk_min"]),
                max_value=int(ranges["bhk_max"]),
                value=int(defaults["bhk"]),
                step=1,
            )
            bath = st.number_input(
                "Bathrooms",
                min_value=1,
                max_value=int(ranges["bath_max"]),
                value=int(defaults["bath"]),
                step=1,
            )

        with col2:
            area_type = st.selectbox("Area Type", options=meta["area_types"])
            total_sqft = st.number_input(
                "Total Area (sq ft)",
                min_value=300.0,
                max_value=float(ranges["sqft_max"]),
                value=float(defaults["total_sqft"]),
                step=50.0,
            )
            balcony = st.number_input(
                "Balconies",
                min_value=0,
                max_value=int(ranges["balcony_max"]),
                value=int(defaults["balcony"]),
                step=1,
            )

        submitted = st.form_submit_button("Predict Price", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "location": location,
                    "area_type": area_type,
                    "bhk": int(bhk),
                    "total_sqft": float(total_sqft),
                    "bath": int(bath),
                    "balcony": int(balcony),
                }
            ]
        )
        predicted_lakhs = max(float(model.predict(input_df)[0]), 0.0)
        price_per_sqft = (predicted_lakhs * 100_000.0) / float(total_sqft)

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if predicted_lakhs >= 100:
                st.metric("Estimated Price", f"₹{predicted_lakhs / 100:.2f} Cr", f"₹{predicted_lakhs:.2f} Lakhs")
            else:
                st.metric("Estimated Price", f"₹{predicted_lakhs:.2f} Lakhs")
        with res_col2:
            st.metric("Estimated Rate", f"₹{price_per_sqft:,.0f} / sq ft")

    with st.expander("Model & Dataset Summary"):
        metrics = meta["metrics"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Test R²", f"{metrics['r2']:.4f}")
        m2.metric("Test MAE", f"₹{metrics['mae_lakhs']:.2f} L")
        m3.metric("Test RMSE", f"₹{metrics['rmse_lakhs']:.2f} L")
        st.write(
            f"Trained on **{meta['train_rows']:,}** rows and evaluated on **{meta['test_rows']:,}** rows "
            f"(**{meta['cleaned_rows']:,}** cleaned from **{meta['raw_rows']:,}** raw listings across "
            f"**{len(meta['locations'])}** location groups)."
        )


if __name__ == "__main__":
    main()
