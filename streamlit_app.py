import os
from datetime import datetime
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Car Insurance Premium Predictor", page_icon="CP", layout="wide")

TARGET = "Insurance Premium Annually (\u20b9)"
PRED_COL = "Predicted Insurance Premium Annually (INR)"
FEATURES = [
    "Driver Age",
    "Driver Experience",
    "Previous Accidents",
    "Annual Mileage (x1000 km)",
    "Car Manufacturing Year",
    "Car Age",
]
MODEL_PATH = "best_car_insurance_premium_model_india_monthly.pkl"
TRAIN_PATH = "car_insurance_premium_dataset_india_inr.csv"
CURRENT_YEAR = datetime.now().year

st.markdown(
    """
    <style>
        :root {
            --bg-1: #0a0f1f;
            --bg-2: #121a2e;
            --brand-1: #123a8c;
            --brand-2: #1f6f8b;
            --brand-3: #f77f00;
            --text-dark: #f4f7ff;
            --text-mid: #c9d4f0;
        }

        .stApp {
            background: linear-gradient(145deg, var(--bg-1) 0%, #0f172a 48%, var(--bg-2) 100%);
            color: var(--text-dark);
        }

        [data-testid="stAppViewContainer"] {
            color: #f4f7ff;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .stMarkdown, .stText, .stCaption, label, p, h1, h2, h3, h4, h5 {
            color: #f4f7ff !important;
        }

        [data-testid="stDataFrame"] {
            background: #0f172a;
            border-radius: 10px;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0c1b33 0%, #142a4c 100%);
        }

        [data-testid="stSidebar"] * {
            color: #f0f5ff !important;
        }

        .hero {
            background: linear-gradient(120deg, var(--brand-1) 0%, var(--brand-2) 55%, #2b9348 100%);
            border-radius: 16px;
            padding: 20px 24px;
            box-shadow: 0 8px 24px rgba(10, 61, 98, 0.25);
            margin-bottom: 12px;
        }

        .hero h1 {
            margin: 0;
            color: #ffffff;
            font-size: 2rem;
        }

        .hero p {
            margin: 8px 0 0 0;
            color: #e8f4ff;
            font-size: 1.02rem;
        }

        .param-card {
            background: #ffffff;
            border: 2px solid #d6e8ff;
            border-radius: 12px;
            padding: 10px 12px;
            margin: 0 0 8px 0;
            box-shadow: 0 6px 14px rgba(31, 111, 139, 0.10);
        }

        .param-card b {
            color: var(--brand-1);
        }

        div[data-baseweb="slider"] > div > div {
            background-color: #f77f00 !important;
        }

        div[data-baseweb="tab-list"] button {
            color: #1c2d4a !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
        }

        div[data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #0a3d62 !important;
            border-bottom: 3px solid #f77f00 !important;
        }

        .stButton > button {
            background: linear-gradient(90deg, #f77f00 0%, #f94144 100%);
            color: white;
            border: none;
            font-weight: 700;
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
        }

        .stButton > button:hover {
            filter: brightness(1.06);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_training_data(path=TRAIN_PATH):
    base_dir = os.path.dirname(__file__)
    abs_path = path if os.path.isabs(path) else os.path.join(base_dir, path)
    if not os.path.exists(abs_path):
        return None
    df = pd.read_csv(abs_path)
    # accept multiple historical target names and normalize to TARGET
    candidate_targets = [
        TARGET,
        "Insurance Premium Annually (INR)",
        "Insurance Premium Monthly (\u20b9)",
        "Insurance Premium (INR)",
        "Insurance Premium ($)",
    ]
    found_target = next((c for c in candidate_targets if c in df.columns), None)
    if found_target is None:
        return None
    # ensure feature columns exist
    if not set(FEATURES + [found_target]).issubset(df.columns):
        return None
    # normalize target to annual INR in TARGET for downstream code
    if found_target == "Insurance Premium Monthly (\u20b9)":
        df[TARGET] = df[found_target] * 12.0
    elif found_target != TARGET:
        df[TARGET] = df[found_target]
    return df


@st.cache_resource
def load_model(model_path=MODEL_PATH):
    # Resolve model path relative to this script so Streamlit finds it
    base_dir = os.path.dirname(__file__)
    abs_path = model_path if os.path.isabs(model_path) else os.path.join(base_dir, model_path)
    if os.path.exists(abs_path):
        try:
            return joblib.load(abs_path)
        except Exception as e:
            # don't crash the app on import; return None and show error later
            print(f"Failed to load model from {abs_path}: {e}")
            return None
    return None


def train_fallback_model(df):
    model = GradientBoostingRegressor(random_state=42)
    model.fit(df[FEATURES], df[TARGET])
    joblib.dump(model, MODEL_PATH)
    return model


def metric_block(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def create_single_prediction_pdf(vertical_df):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.setFillColor(colors.HexColor("#0a3d62"))
    c.drawString(20 * mm, height - 20 * mm, "Car Insurance Annual Premium - Prediction Report")

    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    c.drawString(20 * mm, height - 27 * mm, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    y = height - 40 * mm
    row_h = 9 * mm

    c.setFillColor(colors.HexColor("#d6e8ff"))
    c.rect(20 * mm, y, 170 * mm, row_h, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(23 * mm, y + 3 * mm, "Parameter")
    c.drawString(110 * mm, y + 3 * mm, "Value")
    y -= row_h

    c.setFont("Helvetica", 10)
    fill_toggle = False
    for _, row in vertical_df.iterrows():
        if y < 20 * mm:
            c.showPage()
            y = height - 25 * mm
        if fill_toggle:
            c.setFillColor(colors.HexColor("#f4f8ff"))
            c.rect(20 * mm, y, 170 * mm, row_h, fill=1, stroke=0)
        c.setFillColor(colors.black)
        c.drawString(23 * mm, y + 3 * mm, str(row["Parameter"]))
        c.drawString(110 * mm, y + 3 * mm, str(row["Value"]))
        y -= row_h
        fill_toggle = not fill_toggle

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def create_batch_pdf(result_df):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.setFillColor(colors.HexColor("#0a3d62"))
    c.drawString(20 * mm, height - 20 * mm, "Car Insurance Annual Premium - Batch Prediction Report")

    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    c.drawString(20 * mm, height - 27 * mm, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.drawString(20 * mm, height - 33 * mm, f"Rows predicted: {len(result_df)}")

    y = height - 45 * mm
    preview = result_df[[PRED_COL]].head(20).copy()
    preview.insert(0, "Row", preview.index + 1)

    c.setFillColor(colors.HexColor("#d6e8ff"))
    c.rect(20 * mm, y, 170 * mm, 9 * mm, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(24 * mm, y + 3 * mm, "Row")
    c.drawString(60 * mm, y + 3 * mm, PRED_COL)
    y -= 9 * mm

    c.setFont("Helvetica", 10)
    for _, row in preview.iterrows():
        if y < 20 * mm:
            c.showPage()
            y = height - 25 * mm
        c.drawString(24 * mm, y + 3 * mm, str(int(row["Row"])))
        c.drawString(60 * mm, y + 3 * mm, f"{float(row[PRED_COL]):.2f}")
        y -= 8 * mm

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def as_vertical_table(user_row, pred_value, pred_label=None):
    params = [{"Parameter": col, "Value": user_row.iloc[0][col]} for col in FEATURES]
    int_output_cols = set(FEATURES)
    for item in params:
        if item["Parameter"] in int_output_cols:
            item["Value"] = int(item["Value"])
    if pred_label is None:
        pred_label = PRED_COL
    params.append({"Parameter": pred_label, "Value": round(float(pred_value), 2)})
    return pd.DataFrame(params)


st.markdown(
    """
    <div class="hero">
        <h1>Car Insurance Annual Premium Prediction Dashboard</h1>
        <p>Enter parameters below and click Predict.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# load pre-trained model; no dataset or file uploads needed
model = load_model()
if model is None:
    st.error("Model unavailable. Place 'best_car_insurance_premium_model_india_monthly.pkl' in this folder.")
    st.stop()

# attempt to load training data (optional) and show basic target stats
train_df = load_training_data()
if train_df is not None:
    annual_target_series = train_df[TARGET]
    stats = annual_target_series.describe()
    st.subheader("Training target statistics")
    cols = st.columns(4)
    cols[0].metric("Count", f"{int(stats['count']):,}")
    cols[1].metric("Mean", f"{int(round(stats['mean'])):,}")
    cols[2].metric("Median", f"{int(round(annual_target_series.median())):,}")
    cols[3].metric("Std", f"{int(round(stats['std'])):,}")
    st.write("Range:", f"{int(round(stats['min'])):,} - {int(round(stats['max'])):,}")
    with st.expander("Show training sample and full stats"):
        preview_df = train_df[[*FEATURES]].copy()
        preview_df[TARGET] = annual_target_series
        st.dataframe(preview_df.head(10), use_container_width=True)
        st.write(stats)

# Model output is monthly INR; convert to annual INR for display.

st.subheader("Parameter Section")

p1, p2, p3 = st.columns(3)
with p1:
    st.markdown('<div class="param-card"><b>Driver Profile</b></div>', unsafe_allow_html=True)
    driver_age = st.slider("Driver Age", 18, 80, 29)
    driver_exp = st.slider("Driver Experience", 0, 60, 8)
with p2:
    st.markdown('<div class="param-card"><b>Risk Profile</b></div>', unsafe_allow_html=True)
    prev_acc = st.slider("Previous Accidents", 0, 10, 2)
    annual_mileage = st.slider("Annual Mileage (x1000 km)", 5, 80, 20)
with p3:
    st.markdown('<div class="param-card"><b>Vehicle Profile</b></div>', unsafe_allow_html=True)
    car_year = st.slider("Car Manufacturing Year", 1998, CURRENT_YEAR + 1, 2018)
    car_age = st.slider("Car Age", 0, 30, max(0, CURRENT_YEAR - 2018))

expected_age = max(0, CURRENT_YEAR - car_year)
if abs(expected_age - car_age) > 1:
    st.warning(f"Car Age mismatch: expected around {expected_age} based on manufacturing year.")

user_row = pd.DataFrame([{
    "Driver Age": driver_age,
    "Driver Experience": driver_exp,
    "Previous Accidents": prev_acc,
    "Annual Mileage (x1000 km)": annual_mileage,
    "Car Manufacturing Year": car_year,
    "Car Age": car_age,
}])
if st.button("Predict Premium", type="primary", use_container_width=True):
    pred_monthly = float(model.predict(user_row[FEATURES])[0])
    pred_value = pred_monthly * 12.0
    pred_label = "Predicted Insurance Premium Annually (INR)"
    st.success("Prediction generated")
    st.metric("Predicted Annual Premium (INR)", f"INR {pred_value:,.2f}")

    vertical_df = as_vertical_table(user_row, pred_value, pred_label)
    st.markdown("### Prediction Output (Vertical Table)")
    st.table(vertical_df.set_index("Parameter"))

    pdf_bytes = create_single_prediction_pdf(vertical_df)
    st.download_button(
        "Download Prediction PDF",
        data=pdf_bytes,
        file_name="single_prediction_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

st.caption("Model file: best_car_insurance_premium_model_india_monthly.pkl (monthly model, output converted to annual)")
