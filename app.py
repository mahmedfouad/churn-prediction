import io
import os
import urllib.request
import numpy as np
import pandas as pd
import plotly.express as px
import skops.io as sio
import streamlit as st
from huggingface_hub import hf_hub_download

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Customer Churn Prediction & Action Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CONSTANTS & SCHEMA ---
MODEL_PATH = "model.skops"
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

    # Predict class (0 = Active, 1 = Churning) and probabilities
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

    # Bin continuous numeric columns into clean ranges so mode is meaningful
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
with st.sidebar:
    st.title("Navigation Menu")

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


# ==============================================================================
# VIEWING AREA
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
        st.header("Scheduled Google Drive File Prediction")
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
elif st.session_state["main_nav"] == "Act":
    st.header("⚡ Act — Churn Analytics Dashboard")

    has_batch = st.session_state["batch_results"] is not None
    has_sched = st.session_state["scheduled_results"] is not None

    if not has_batch and not has_sched:
        st.info(
            "No prediction data available yet. Please run **Batch Prediction** or **Scheduled Prediction** under the **Predict** menu first."
        )
        st.stop()

    # Top Filter when both or either prediction dataset is available
    st.markdown("#### Select Data Source to Act On")
    f_col1, f_col2, _ = st.columns([1, 1, 2])
    with f_col1:
        use_batch = st.checkbox("Act on Batch Prediction", value=has_batch, disabled=not has_batch)
    with f_col2:
        use_sched = st.checkbox("Act on Scheduled Prediction", value=has_sched, disabled=not has_sched)

    frames_to_combine = []
    if use_batch and has_batch:
        frames_to_combine.append(st.session_state["batch_results"])
    if use_sched and has_sched:
        frames_to_combine.append(st.session_state["scheduled_results"])

    if not frames_to_combine:
        st.warning("Please tick at least one prediction source above to view analytics.")
        st.stop()

    active_df = pd.concat(frames_to_combine, ignore_index=True)
    churning_df = active_df[active_df["predicted churn status"] == "Churning"]

    st.divider()

    # --- TOP MIDDLE KPI CARDS ---
    total_customers = len(active_df)
    churning_count = len(churning_df)
    churn_rate = (churning_count / total_customers * 100) if total_customers > 0 else 0.0
    predicted_revenue_loss = churning_df["monthly_fee"].sum() if not churning_df.empty else 0.0

    _, kpi_col1, kpi_col2, _ = st.columns([0.5, 1.5, 1.5, 0.5])
    with kpi_col1:
        st.metric(
            label="Predicted Churn Rate",
            value=f"{churn_rate:.1f}%",
            help="Customers with predicted churn status 'Churning' divided by total customers.",
        )
    with kpi_col2:
        st.metric(
            label="Predicted Revenue Loss",
            value=f"{predicted_revenue_loss:,.2f} USD",
            help="Sum of monthly_fee for all predicted 'Churning' customers.",
        )

    st.divider()

    # --- CHARTS ROW ---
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
            color_continuous_scale="Blues",
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(
            height=480,
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Importance Score (%)",
            yaxis_title="",
            margin=dict(l=10, r=40, t=20, b=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with chart_col2:
        st.subheader("Top Churning Segment (Mode % per Attribute)")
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
                color_continuous_scale="Reds",
            )
            fig_seg.update_traces(textposition="outside")
            fig_seg.update_layout(
                height=480,
                showlegend=False,
                coloraxis_showscale=False,
                xaxis_title="Share of Churning Customers (%)",
                xaxis=dict(range=[0, 115]),
                yaxis_title="",
                margin=dict(l=10, r=60, t=20, b=20),
            )
            st.plotly_chart(fig_seg, use_container_width=True)
