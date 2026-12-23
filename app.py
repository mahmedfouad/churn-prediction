import base64
import hashlib
import hmac
import io
import json
import os
import urllib.request
import numpy as np
import pandas as pd
import plotly.express as px
import skops.io as sio
import streamlit as st
from huggingface_hub import hf_hub_download

# --- PAGE CONFIGURATION (Must be the very first Streamlit command) ---
st.set_page_config(
    page_title="Customer Churn Prediction & Action Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CONSTANTS & SCHEMA ---
MODEL_PATH = "model.skops"
LOGO_PATH = "logo.png"  # Save your logo image in the GitHub repo root as logo.png
GITHUB_RAW_MODEL_URL = "https://raw.githubusercontent.com/mahmedfouad/churn-prediction/main/model.skops"
TRUSTED_TYPES = [
    "numpy.dtype",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]

FEATURE_COLUMNS = [
    "age",
    "gender",
    "subscription_type",
    "watch_hours",
    "last_login_days",
    "region",
    "device",
    "monthly_fee",
    "payment_method",
    "number_of_profiles",
    "avg_watch_time_per_day",
    "favorite_genre",
]

# Static Feature Importance from model artifact (converted to %)
STATIC_IMPORTANCE_DATA = pd.DataFrame({
    "Attribute": [
        "avg_watch_time_per_day",
        "payment_method",
        "subscription_type",
        "watch_hours",
        "last_login_days",
        "number_of_profiles",
        "monthly_fee",
        "favorite_genre",
        "device",
        "region",
        "gender",
        "age",
    ],
    "Importance (%)": [
        round(0.27836758 * 100, 2),
        round(0.17418988 * 100, 2),
        round(0.11136540 * 100, 2),
        round(0.10703233 * 100, 2),
        round(0.07416801 * 100, 2),
        round(0.064137734 * 100, 2),
        round(0.06155838 * 100, 2),
        round(0.04066302 * 100, 2),
        round(0.03704490 * 100, 2),
        round(0.03523308 * 100, 2),
        round(0.008844178 * 100, 2),
        round(0.0073955385 * 100, 2),
    ],
}).sort_values(by="Importance (%)", ascending=True)


# --- LOGO & CUSTOM THEME STYLING ---
def get_logo_base64() -> str:
    """Loads logo.png from the repo root as base64 for crisp HTML placement."""
    for candidate in [LOGO_PATH, "logo.jpg", "logo.jpeg", "assets/logo.png"]:
        if os.path.exists(candidate):
            with open(candidate, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
    return ""


def apply_custom_theme():
    """Applies pure black background with White, Orange (#FF8C00), and Yellow (#FBB917) brand styling."""
    st.markdown(
        """
        <style>
        /* Pure Black Background Across Main App, Header & Sidebar */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #000000 !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0A0A0A !important;
            border-right: 1px solid #262626 !important;
        }

        /* Headings & Typography in White / Yellow */
        h1, h2, h3 {
            color: #FBB917 !important;
        }
        h4, h5, h6, p, label, .stMarkdown, .stCaption {
            color: #FFFFFF !important;
        }

        /* Primary Buttons (Orange -> Yellow Gradient with Bold Black Text) */
        button[kind="primary"], div.stDownloadButton > button {
            background: linear-gradient(90deg, #FF7A00 0%, #FBB917 100%) !important;
            color: #000000 !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
            transition: all 0.2s ease-in-out !important;
        }
        button[kind="primary"]:hover, div.stDownloadButton > button:hover {
            filter: brightness(1.12);
            transform: translateY(-1px);
            box-shadow: 0 4px 14px rgba(251, 185, 23, 0.35) !important;
        }

        /* Secondary Buttons (Dark Card with Orange Border & White Text) */
        button[kind="secondary"] {
            background-color: #121212 !important;
            color: #FFFFFF !important;
            border: 1px solid #FF7A00 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        button[kind="secondary"]:hover {
            background-color: #1F1508 !important;
            border-color: #FBB917 !important;
            color: #FBB917 !important;
        }

        /* Form Containers & Input Controls */
        [data-testid="stForm"] {
            background-color: #0D0D0D !important;
            border: 1px solid #2B2B2B !important;
            border-radius: 12px !important;
            padding: 1.25rem !important;
        }
        input, [data-baseweb="select"] > div {
            background-color: #141414 !important;
            color: #FFFFFF !important;
            border-color: #3D3D3D !important;
        }

        /* KPI Metric Cards */
        [data-testid="stMetric"] {
            background-color: #0F0F0F !important;
            border: 1px solid #FF7A00 !important;
            border-left: 5px solid #FBB917 !important;
            border-radius: 10px !important;
            padding: 1rem 1.25rem !important;
        }
        [data-testid="stMetricLabel"] {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            color: #FBB917 !important;
            font-weight: 800 !important;
        }

        /* Radio & Checkbox Accent */
        [data-testid="stRadio"] label, [data-testid="stCheckbox"] label {
            color: #FFFFFF !important;
        }
        hr {
            border-color: #262626 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


#def render_top_right_logo():
#    """Renders the brand logo cleanly in the top-right corner of the main viewing area."""
 #   logo_b64 = get_logo_base64()
  #  if logo_b64:
   #     st.markdown(
    #        f"""
     #       <div style="display: flex; justify-content: flex-end; align-items: center; margin-bottom: 0.5rem;">
      #          <img src="data:image/png;base64,{logo_b64}" style="max-height: 58px; object-fit: contain;" alt="Brand Logo">
       #     </div>
        #    """,
         #   unsafe_allow_html=True,
        #)


def render_centered_login_logo():
    """Renders the brand logo centered above the login box."""
    logo_b64 = get_logo_base64()
    if logo_b64:
        st.markdown(
            f"""
            <div style="display: flex; justify-content: center; align-items: center; margin-top: 1rem; margin-bottom: 1.25rem;">
                <img src="data:image/png;base64,{logo_b64}" style="max-height: 85px; object-fit: contain;" alt="Brand Logo">
            </div>
            """,
            unsafe_allow_html=True,
        )


apply_custom_theme()


# =====================================================================
# LOGIN / AUTHENTICATION BLOCK
# =====================================================================
def _fingerprint(password: str) -> str:
    """One-way fingerprint of a password, used to detect password resets."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def load_users() -> dict:
    """
    Read the user list from Streamlit Secrets ([users] section).
    Fallback: APP_USERS environment variable as JSON, e.g. {"user1": "pass1"}.
    """
    users = {}
    try:
        if "users" in st.secrets:
            users = {str(k): str(v) for k, v in st.secrets["users"].items()}
    except Exception:
        users = {}

    if not users:
        try:
            users = json.loads(os.environ.get("APP_USERS", "{}"))
        except json.JSONDecodeError:
            users = {}
    return users


def check_login() -> bool:
    users = load_users()

    current_user = st.session_state.get("auth_user")
    if current_user:
        stored_pw = users.get(current_user)
        if stored_pw is not None and hmac.compare_digest(
            _fingerprint(stored_pw), st.session_state.get("auth_fp", "")
        ):
            return True
        st.session_state.clear()
        st.warning("Your session has ended. Please log in again.")

    # Centered Login Layout with Logo in the middle before login details
    _, center_col, _ = st.columns([1, 1.4, 1])
    with center_col:
        render_centered_login_logo()
        st.markdown(
            "<h2 style='text-align: center; color: #FBB917;'>Welcome to Customer Churn Prediction Model</h2>",
            unsafe_allow_html=True,
        )
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)

        if submitted:
            username = username.strip()
            stored_pw = users.get(username)
            if stored_pw is not None and hmac.compare_digest(
                password.encode("utf-8"), stored_pw.encode("utf-8")
            ):
                st.session_state["auth_user"] = username
                st.session_state["auth_fp"] = _fingerprint(stored_pw)
                st.rerun()
            else:
                st.error("Invalid username or password.")
    return False


if not check_login():
    st.stop()


# --- CACHED MODEL LOADER ---
@st.cache_resource
def load_churn_model():
    if not os.path.exists(MODEL_PATH):
        try:
            urllib.request.urlretrieve(GITHUB_RAW_MODEL_URL, MODEL_PATH)
        except Exception as e:
            st.error(f"Could not find local `{MODEL_PATH}` or download from GitHub: {e}")
            st.stop()
    return sio.load(MODEL_PATH, trusted=TRUSTED_TYPES)


# --- HELPER FUNCTIONS ---
def run_predictions(model, df_input: pd.DataFrame) -> pd.DataFrame:
    """Validates columns, runs model inference, and appends predicted status & confidence."""
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df_input.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    df_result = df_input.copy()
    X = df_result[FEATURE_COLUMNS].copy()

    preds = model.predict(X)
    probs = model.predict_proba(X)

    # Confidence = probability of the predicted class as a percentage
    pred_confidences = np.where(preds == 1, probs[:, 1], probs[:, 0]) * 100

    df_result["predicted churn status"] = np.where(preds == 1, "Churning", "Active")
    df_result["Confidence"] = np.round(pred_confidences, 2).astype(str) + "%"
    df_result["_confidence_num"] = np.round(pred_confidences, 2)
    return df_result


def convert_df_to_excel(df: pd.DataFrame) -> bytes:
    """Exports dataframe (excluding internal helper columns) to an Excel byte stream."""
    export_df = df.drop(columns=["_confidence_num"], errors="ignore")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Churn_Predictions")
    return output.getvalue()


def compute_top_churning_segments(df_churning: pd.DataFrame) -> pd.DataFrame:
    """Finds the top (mode) category/range and its % share across all 12 attributes for Churning rows."""
    if df_churning.empty:
        return pd.DataFrame(columns=["Attribute", "Top Segment", "Share (%)", "Label"])

    binned_df = df_churning[FEATURE_COLUMNS].copy()

    binned_df["age"] = pd.cut(
        binned_df["age"], bins=[17, 25, 35, 45, 55, 75], labels=["18-25", "26-35", "36-45", "46-55", "56-70"]
    ).astype(str)
    binned_df["watch_hours"] = pd.cut(
        binned_df["watch_hours"], bins=[-1, 10, 25, 50, 120], labels=["0-10 hrs", "10-25 hrs", "25-50 hrs", "50+ hrs"]
    ).astype(str)
    binned_df["last_login_days"] = pd.cut(
        binned_df["last_login_days"], bins=[-1, 7, 15, 30, 65], labels=["0-7 days", "8-15 days", "16-30 days", "31-60 days"]
    ).astype(str)
    binned_df["avg_watch_time_per_day"] = pd.cut(
        binned_df["avg_watch_time_per_day"],
        bins=[-1, 0.5, 1.5, 3.0, 6.0],
        labels=["<0.5 hr/day", "0.5-1.5 hrs/day", "1.5-3.0 hrs/day", "3.0+ hrs/day"],
    ).astype(str)
    binned_df["monthly_fee"] = binned_df["monthly_fee"].apply(lambda x: f"${x:.2f}")
    binned_df["number_of_profiles"] = binned_df["number_of_profiles"].apply(lambda x: f"{int(x)} profiles")

    records = []
    total_churners = len(binned_df)
    for col in FEATURE_COLUMNS:
        vc = binned_df[col].value_counts()
        top_val = str(vc.index[0])
        top_pct = round((vc.iloc[0] / total_churners) * 100, 1)
        records.append({
            "Attribute": col,
            "Top Segment": top_val,
            "Share (%)": top_pct,
            "Label": f"{col}: {top_val} ({top_pct}%)",
        })

    seg_df = pd.DataFrame(records).sort_values(by="Share (%)", ascending=True)
    return seg_df


# --- SESSION STATE INITIALIZATION ---
if "main_nav" not in st.session_state:
    st.session_state["main_nav"] = "Predict"
if "predict_sub" not in st.session_state:
    st.session_state["predict_sub"] = "Single Prediction"
if "batch_results" not in st.session_state:
    st.session_state["batch_results"] = None
if "scheduled_results" not in st.session_state:
    st.session_state["scheduled_results"] = None

model = load_churn_model()


# --- LEFT SIDEBAR MENU ---
import base64
with st.sidebar:
    if os.path.exists("logo.png"):
        with open("logo.png", "rb") as img_file:
            logo_b64 = base64.b64encode(img_file.read()).decode("utf-8")
        st.markdown(
            f"""
            <div style="text-align: center; padding-bottom: 0.5rem;">
                <img src="data:image/png;base64,{logo_b64}" style="max-height: 60px; width: auto; margin-bottom: 0.35rem;" alt="Insightslab Logo"/>
                <div style="color: #9E9E9E; font-size: 0.9rem; font-weight: 500;">Churn Prediction Service</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='text-align: center; color: #9E9E9E; font-size: 0.9rem; padding-bottom: 0.5rem;'>Churn Prediction Service</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.title("Navigation Menu")

#with st.sidebar:
    #st.title("Navigation Menu")
    if st.button(
        "🔮 Predict",
        use_container_width=True,
        type="primary" if st.session_state["main_nav"] == "Predict" else "secondary",
    ):
        st.session_state["main_nav"] = "Predict"
        st.rerun()

    if st.session_state["main_nav"] == "Predict":
        st.markdown("##### Prediction Modes")
        sub_choice = st.radio(
            "Select mode:",
            options=["Single Prediction", "Batch Prediction", "Scheduled Prediction"],
            index=["Single Prediction", "Batch Prediction", "Scheduled Prediction"].index(
                st.session_state["predict_sub"]
            ),
            label_visibility="collapsed",
        )
        st.session_state["predict_sub"] = sub_choice

    st.divider()

    if st.button(
        "⚡ Act",
        use_container_width=True,
        type="primary" if st.session_state["main_nav"] == "Act" else "secondary",
    ):
        st.session_state["main_nav"] = "Act"
        st.rerun()

    st.divider()
    st.caption(f"Logged in as **{st.session_state['auth_user']}**")
    if st.button("Log out", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# ==============================================================================
# VIEWING AREA (Top-Right Logo on All Authenticated Pages)
# ==============================================================================

if st.session_state["main_nav"] == "Predict":
    mode = st.session_state["predict_sub"]

    # --------------------------------------------------------------------------
    # SUB-BUTTON (1): SINGLE PREDICTION
    # --------------------------------------------------------------------------
    if mode == "Single Prediction":
        st.header("Single Customer Churn Prediction")
        st.caption("Select customer attributes from the dropdown menus below and click **Predict**.")

        with st.form("single_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.selectbox("age", options=list(range(18, 71)), index=22)
                gender = st.selectbox("gender", options=["Female", "Male", "Other"])
                subscription_type = st.selectbox("subscription_type", options=["Basic", "Standard", "Premium"])
                monthly_fee = st.selectbox("monthly_fee (USD)", options=[8.99, 13.99, 17.99], index=1)

            with col2:
                watch_hours = st.selectbox(
                    "watch_hours",
                    options=[round(x * 0.5, 2) for x in range(1, 222)],
                    index=24,
                )
                last_login_days = st.selectbox("last_login_days", options=list(range(0, 61)), index=10)
                avg_watch_time_per_day = st.selectbox(
                    "avg_watch_time_per_day",
                    options=[round(x * 0.05, 2) for x in range(1, 100)],
                    index=15,
                )
                number_of_profiles = st.selectbox("number_of_profiles", options=[1, 2, 3, 4, 5], index=2)

            with col3:
                region = st.selectbox(
                    "region",
                    options=["Africa", "Asia", "Europe", "North America", "Oceania", "South America"],
                )
                device = st.selectbox(
                    "device",
                    options=["Desktop", "Laptop", "Mobile", "TV", "Tablet"],
                )
                payment_method = st.selectbox(
                    "payment_method",
                    options=["Credit Card", "Crypto", "Debit Card", "Gift Card", "PayPal"],
                )
                favorite_genre = st.selectbox(
                    "favorite_genre",
                    options=["Action", "Comedy", "Documentary", "Drama", "Horror", "Romance", "Sci-Fi"],
                )

            submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame([{
                "age": float(age),
                "gender": gender,
                "subscription_type": subscription_type,
                "watch_hours": float(watch_hours),
                "last_login_days": float(last_login_days),
                "region": region,
                "device": device,
                "monthly_fee": float(monthly_fee),
                "payment_method": payment_method,
                "number_of_profiles": float(number_of_profiles),
                "avg_watch_time_per_day": float(avg_watch_time_per_day),
                "favorite_genre": favorite_genre,
            }])

            result_df = run_predictions(model, input_df)
            display_df = result_df.drop(columns=["_confidence_num"])

            st.subheader("Prediction Result")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            excel_bytes = convert_df_to_excel(result_df)
            st.download_button(
                label="📥 Download Prediction as Excel (.xlsx)",
                data=excel_bytes,
                file_name="single_customer_churn_prediction.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    # --------------------------------------------------------------------------
    # SUB-BUTTON (2): BATCH PREDICTION
    # --------------------------------------------------------------------------
    elif mode == "Batch Prediction":
        st.header("Batch Customer Churn Prediction")
        st.caption("Upload an Excel file (`.xlsx` or `.xls`) containing all 12 required customer columns.")

        uploaded_file = st.file_uploader("Upload Customer Excel File", type=["xlsx", "xls"])

        if uploaded_file is not None:
            try:
                with st.spinner("Reading Excel file and generating churn predictions..."):
                    raw_df = pd.read_excel(uploaded_file)
                    batch_pred_df = run_predictions(model, raw_df)
                    st.session_state["batch_results"] = batch_pred_df

                st.success(f"Predictions completed for **{len(batch_pred_df):,}** customers!")
                display_df = batch_pred_df.drop(columns=["_confidence_num"])
                st.dataframe(display_df.head(500), use_container_width=True, hide_index=True)
                if len(display_df) > 500:
                    st.info("Showing first 500 rows in preview. All rows are included in the Excel download.")

                excel_bytes = convert_df_to_excel(batch_pred_df)
                st.download_button(
                    label="📥 Download Batch Predictions as Excel (.xlsx)",
                    data=excel_bytes,
                    file_name="batch_churn_predictions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                )
            except Exception as e:
                st.error(f"Error processing uploaded file: {e}")

    # --------------------------------------------------------------------------
    # SUB-BUTTON (3): SCHEDULED PREDICTION
    # --------------------------------------------------------------------------
    elif mode == "Scheduled Prediction":
        st.header("Scheduled File Prediction")
        st.caption(
            "Fetches the latest customer file synced from your Google Drive via the scheduled pipeline and runs live predictions."
        )

        if st.button("🔄 Fetch Latest Scheduled File & Predict", type="primary"):
            try:
                hf_token = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN"))
                hf_repo_id = st.secrets.get("HF_REPO_ID", os.getenv("HF_REPO_ID"))

                if not hf_token or not hf_repo_id:
                    st.warning("Please configure `HF_TOKEN` and `HF_REPO_ID` in Streamlit Secrets first.")
                else:
                    with st.spinner("Fetching latest synced file from cloud storage and running model..."):
                        local_path = hf_hub_download(
                            repo_id=hf_repo_id,
                            filename="latest_synced_input.parquet",
                            repo_type="dataset",
                            token=hf_token,
                            force_download=True,
                        )
                        synced_df = pd.read_parquet(local_path)
                        sched_pred_df = run_predictions(model, synced_df)
                        st.session_state["scheduled_results"] = sched_pred_df

                    st.success(
                        f"Successfully processed **{len(sched_pred_df):,}** records from the latest scheduled file!"
                    )
            except Exception as e:
                st.error(f"Could not fetch or process scheduled file: {e}")

        if st.session_state["scheduled_results"] is not None:
            sched_df = st.session_state["scheduled_results"]
            display_df = sched_df.drop(columns=["_confidence_num"])
            st.dataframe(display_df.head(500), use_container_width=True, hide_index=True)

            if len(display_df) <= 1_048_576:
                excel_bytes = convert_df_to_excel(sched_df)
                st.download_button(
                    label="📥 Download Scheduled Predictions as Excel (.xlsx)",
                    data=excel_bytes,
                    file_name="scheduled_churn_predictions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            else:
                st.warning("Dataset exceeds Excel's 1,048,576-row limit. Exporting top 1,048,575 rows to Excel.")
                excel_bytes = convert_df_to_excel(sched_df.head(1_048_575))
                st.download_button(
                    label="📥 Download Top 1M Scheduled Predictions (.xlsx)",
                    data=excel_bytes,
                    file_name="scheduled_churn_predictions_part1.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

# ==============================================================================
# ACT DASHBOARD VIEWING AREA
# ==============================================================================

# ==============================================================================
# REPLACEMENT BLOCK FOR: elif st.session_state["main_nav"] == "Act":
# Replace everything from `elif st.session_state["main_nav"] == "Act":` to the end
# of `app.py` with the block below.
# ==============================================================================
elif st.session_state["main_nav"] == "Act":
    st.header("⚡ ACT | Measure impact on the business and explore proactive ways to reduce the damage")

    has_batch = st.session_state["batch_results"] is not None
    has_sched = st.session_state["scheduled_results"] is not None

    if not has_batch and not has_sched:
        st.info(
            "No prediction data available yet. Please run **Batch Prediction** or **Scheduled Prediction** under the **Predict** menu first."
        )
        st.stop()

    st.markdown("#### Select Data Source to Act On")
    f_col1, f_col2, _ = st.columns([1, 1, 2])
    with f_col1:
        use_batch = st.checkbox("Act on Batch Prediction", value=has_batch, disabled=not has_batch)
    with f_col2:
        use_sched = st.checkbox("Act on Scheduled Prediction", value=has_sched, disabled=not has_sched)

    frames_to_combine = []
    batch_count = 0
    sched_count = 0

    if use_batch and has_batch:
        batch_df = st.session_state["batch_results"].copy()
        batch_df["_data_source"] = "Batch"
        batch_count = len(batch_df)
        frames_to_combine.append(batch_df)
    if use_sched and has_sched:
        sched_df = st.session_state["scheduled_results"].copy()
        sched_df["_data_source"] = "Scheduled"
        sched_count = len(sched_df)
        frames_to_combine.append(sched_df)
    #old table
    #frames_to_combine = []
    #batch_count = 0
    #sched_count = 0

    #if use_batch and has_batch:
        #batch_count = len(st.session_state["batch_results"])
        #frames_to_combine.append(st.session_state["batch_results"])
    #if use_sched and has_sched:
        #sched_count = len(st.session_state["scheduled_results"])
        #frames_to_combine.append(st.session_state["scheduled_results"])
#old one
    if not frames_to_combine:
        st.warning("Please tick at least one prediction source above to view analytics.")
        st.stop()

    total_processed = batch_count + sched_count

    # --- (1) PROCESSED RECORDS CARD (Centered, Horizontal Metrics) ---
    _, proc_center, _ = st.columns([0.5, 3, 0.5])
    with proc_center:
        st.markdown(
            f"""
            <div style="
                background-color: #0F0F0F;
                border: 1px solid #FF7A00;
                border-top: 4px solid #FBB917;
                border-radius: 10px;
                padding: 1rem 1.5rem;
                margin-top: 0.75rem;
                margin-bottom: 0.5rem;
            ">
                <div style="text-align: center; color: #FBB917; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.75rem;">
                    Processed Records
                </div>
                <div style="display: flex; justify-content: space-around; align-items: center; text-align: center; flex-wrap: wrap; gap: 1rem;">
                    <div>
                        <div style="color: #FFFFFF; font-size: 0.9rem; opacity: 0.85;">Total</div>
                        <div style="color: #FBB917; font-size: 1.65rem; font-weight: 800;">{total_processed:,}</div>
                    </div>
                    <div style="border-left: 1px solid #2B2B2B; height: 2.5rem;"></div>
                    <div>
                        <div style="color: #FFFFFF; font-size: 0.9rem; opacity: 0.85;">Batch Prediction</div>
                        <div style="color: #FFFFFF; font-size: 1.65rem; font-weight: 700;">{batch_count:,}</div>
                    </div>
                    <div style="border-left: 1px solid #2B2B2B; height: 2.5rem;"></div>
                    <div>
                        <div style="color: #FFFFFF; font-size: 0.9rem; opacity: 0.85;">Scheduled Prediction</div>
                        <div style="color: #FFFFFF; font-size: 1.65rem; font-weight: 700;">{sched_count:,}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_df = pd.concat(frames_to_combine, ignore_index=True)
    churning_df = active_df[active_df["predicted churn status"] == "Churning"]

    st.divider()

    # --- (2) ESTIMATED CHURN IMPACT SECTION ---
    st.markdown(
        "<h3 style='text-align: center; color: #FBB917; margin-bottom: 0.75rem;'>Estimated Churn Impact</h3>",
        unsafe_allow_html=True,
    )

    total_customers = len(active_df)
    churning_count = len(churning_df)
    churn_rate = (churning_count / total_customers * 100) if total_customers > 0 else 0.0
    predicted_revenue_loss = churning_df["monthly_fee"].sum() if not churning_df.empty else 0.0

    _, kpi_col1, kpi_col2, _ = st.columns([0.5, 1.5, 1.5, 0.5])
    with kpi_col1:
        st.metric(
            label="**Predicted Churn Rate**",
            value=f"{churn_rate:.0f}%",
            help="Customers with predicted churn status 'Churning' divided by total customers.",
        )
    with kpi_col2:
        st.metric(
            label="**Monthly Predicted Revenue Loss**",
            value=f"{predicted_revenue_loss:,.2f} USD",
            help="Sum of monthly_fee for all predicted 'Churning' customers.",
        )

    st.divider()

    # --- (3) EXPLORE AND PRIORITIZE CORRECTIVE ACTIONS SECTION ---
    st.markdown(
        "<h3 style='text-align: center; color: #FBB917; margin-bottom: 0.75rem;'>Explore and Prioritize Corrective Actions</h3>",
        unsafe_allow_html=True,
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Churn Feature Importance")
        fig_imp = px.bar(
            STATIC_IMPORTANCE_DATA,
            x="Importance (%)",
            y="Attribute",
            orientation="h",
            text=STATIC_IMPORTANCE_DATA["Importance (%)"].apply(lambda x: f"{x:.1f}%"),
            color="Importance (%)",
            color_continuous_scale=["#FFFFFF", "#FBB917", "#FF7A00"],
        )
        fig_imp.update_traces(textposition="outside", textfont=dict(color="#FFFFFF"))
        fig_imp.update_layout(
            height=480,
            paper_bgcolor="#000000",
            plot_bgcolor="#0A0A0A",
            font=dict(color="#FFFFFF"),
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Importance Score (%)",
            yaxis_title="",
            xaxis=dict(gridcolor="#262626", range=[0, 34]),
            yaxis=dict(gridcolor="#262626"),
            margin=dict(l=10, r=40, t=20, b=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with chart_col2:
        st.subheader("Top Churning Segments")
        if churning_df.empty:
            st.success("0 customers predicted as Churning in the selected dataset!")
        else:
            seg_df = compute_top_churning_segments(churning_df)
            fig_seg = px.bar(
                seg_df,
                x="Share (%)",
                y="Attribute",
                orientation="h",
                text=seg_df.apply(lambda r: f"{r['Top Segment']} ({r['Share (%)']}%)", axis=1),
                color="Share (%)",
                color_continuous_scale=["#FFFFFF", "#FBB917", "#FF7A00"],
            )
            fig_seg.update_traces(textposition="outside", textfont=dict(color="#FFFFFF"))
            fig_seg.update_layout(
                height=480,
                paper_bgcolor="#000000",
                plot_bgcolor="#0A0A0A",
                font=dict(color="#FFFFFF"),
                showlegend=False,
                coloraxis_showscale=False,
                xaxis_title="Share of Churning Customers (%)",
                xaxis=dict(gridcolor="#262626", range=[0, 120]),
                yaxis=dict(gridcolor="#262626"),
                margin=dict(l=10, r=60, t=20, b=20),
            )
            st.plotly_chart(fig_seg, use_container_width=True)

        # --- PRIORITIZATION SUMMARY & CUSTOMER-LEVEL EXPORT ---
    if not churning_df.empty:
        st.divider()
        st.markdown(
            "<h3 style='text-align: center; color: #FBB917; margin-bottom: 0.75rem;'>Prioritization Summary</h3>",
            unsafe_allow_html=True,
        )

        # Rank segments from highest Share (%) = P1 down to P12
        ranked_segments = seg_df.sort_values(by="Share (%)", ascending=False).reset_index(drop=True)
        ranked_segments["Priority"] = [f"P{i + 1}" for i in range(len(ranked_segments))]

        # Helper to bin active_df identically to compute_top_churning_segments
        def _bin_features(df_in: pd.DataFrame) -> pd.DataFrame:
            b = df_in[FEATURE_COLUMNS].copy()
            b["age"] = pd.cut(
                b["age"], bins=[17, 25, 35, 45, 55, 75], labels=["18-25", "26-35", "36-45", "46-55", "56-70"]
            ).astype(str)
            b["watch_hours"] = pd.cut(
                b["watch_hours"], bins=[-1, 10, 25, 50, 120], labels=["0-10 hrs", "10-25 hrs", "25-50 hrs", "50+ hrs"]
            ).astype(str)
            b["last_login_days"] = pd.cut(
                b["last_login_days"], bins=[-1, 7, 15, 30, 65], labels=["0-7 days", "8-15 days", "16-30 days", "31-60 days"]
            ).astype(str)
            b["avg_watch_time_per_day"] = pd.cut(
                b["avg_watch_time_per_day"],
                bins=[-1, 0.5, 1.5, 3.0, 6.0],
                labels=["<0.5 hr/day", "0.5-1.5 hrs/day", "1.5-3.0 hrs/day", "3.0+ hrs/day"],
            ).astype(str)
            b["monthly_fee"] = b["monthly_fee"].apply(lambda x: f"${x:.2f}")
            b["number_of_profiles"] = b["number_of_profiles"].apply(lambda x: f"{int(x)} profiles")
            return b

        binned_active = _bin_features(active_df)

        # Assign highest matching priority (P1 -> P12) to each customer record
        assigned_priorities = pd.Series("Other", index=active_df.index)
        for _, row in ranked_segments.iloc[::-1].iterrows():
            attr = row["Attribute"]
            seg_val = str(row["Top Segment"])
            prio_label = row["Priority"]
            mask = binned_active[attr].astype(str) == seg_val
            assigned_priorities[mask] = prio_label

        prioritized_df = active_df.copy()
        prioritized_df["Priority"] = assigned_priorities

        # Build summary table across P1..P12 (plus Other if any)
        priority_order = [f"P{i + 1}" for i in range(len(ranked_segments))]
        if (prioritized_df["Priority"] == "Other").any():
            priority_order.append("Other")

        summary_rows = []
        for p in priority_order:
            sub = prioritized_df[prioritized_df["Priority"] == p]
            total_rec = len(sub)
            batch_rec = int((sub["_data_source"] == "Batch").sum())
            sched_rec = int((sub["_data_source"] == "Scheduled").sum())
            summary_rows.append({
                "Priority": p,
                "Total records": total_rec,
                "Batch Prediction Records": batch_rec,
                "Scheduled Prediction Records": sched_rec,
            })

        summary_table_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_table_df, use_container_width=True, hide_index=True)

        # Customer-level Excel export (clean internal helper columns before export)
        export_prioritized_df = prioritized_df.drop(columns=["_confidence_num", "_data_source"], errors="ignore")
        prio_excel_bytes = convert_df_to_excel(export_prioritized_df)

        st.download_button(
            label="📥 download customer level prioritization file",
            data=prio_excel_bytes,
            file_name="customer_level_prioritization.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
