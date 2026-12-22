import json
import os
import pandas as pd
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from huggingface_hub import HfApi

# --- CONFIGURATION ---
DRIVE_FOLDER_ID = os.environ["DRIVE_FOLDER_ID"]
HF_REPO_ID = "ahmedkindi/churn-predictions-output"
HF_TOKEN = os.environ["HF_TOKEN"]

LOCAL_RAW_FILE = "temp_drive_file"
LOCAL_PARQUET_FILE = "latest_synced_input.parquet"
LOCAL_META_FILE = "sync_metadata.json"

REQUIRED_COLUMNS = [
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


def get_drive_service():
    creds_info = json.loads(os.environ["GCP_SA_KEY"])
    creds = service_account.Credentials.from_service_account_info(
        creds_info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    return build("drive", "v3", credentials=creds)


def fetch_latest_file():
    service = get_drive_service()

    query = (
        f"'{DRIVE_FOLDER_ID}' in parents and trashed = false and ("
        "mimeType = 'text/csv' or "
        "mimeType = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' or "
        "mimeType = 'application/vnd.ms-excel')"
    )

    results = (
        service.files()
        .list(
            q=query,
            orderBy="createdTime desc",
            pageSize=1,
            fields="files(id, name, mimeType, createdTime)",
        )
        .execute()
    )

    files = results.get("files", [])
    if not files:
        raise FileNotFoundError("No CSV or Excel files found in the shared Google Drive folder.")

    latest = files[0]
    file_id = latest["id"]
    file_name = latest["name"]
    created_time = latest["createdTime"]
    print(f"Found newest file: '{file_name}' (Created: {created_time})")

    ext = ".csv" if file_name.lower().endswith(".csv") else ".xlsx"
    local_download_path = LOCAL_RAW_FILE + ext

    # Stream download in 50 MB chunks so large files (100s of MBs) never exceed memory
    request = service.files().get_media(fileId=file_id)
    with open(local_download_path, "wb") as f:
        downloader = MediaIoBaseDownload(f, request, chunksize=50 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"Download progress: {int(status.progress() * 100)}%")

    return local_download_path, file_name, created_time


def convert_to_parquet(local_path: str):
    print("Reading file and validating schema...")
    if local_path.endswith(".csv"):
        df = pd.read_csv(local_path)
    else:
        df = pd.read_excel(local_path)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded file is missing required columns: {missing}")

    # Save as compressed Parquet so Streamlit Cloud loads 100s of MBs fast with low RAM
    df.to_parquet(LOCAL_PARQUET_FILE, index=False, compression="snappy")
    print(f"Converted {len(df):,} rows to {LOCAL_PARQUET_FILE}")
    return len(df)


def upload_to_hf(source_name: str, created_time: str, row_count: int):
    api = HfApi(token=HF_TOKEN)

    meta = {
        "source_filename": source_name,
        "drive_created_time": created_time,
        "row_count": row_count,
    }
    with open(LOCAL_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    api.upload_file(
        path_or_fileobj=LOCAL_PARQUET_FILE,
        path_in_repo="latest_synced_input.parquet",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"Sync latest Drive file: {source_name}",
    )
    api.upload_file(
        path_or_fileobj=LOCAL_META_FILE,
        path_in_repo="sync_metadata.json",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"Update metadata for: {source_name}",
    )
    print(f"Successfully synced '{source_name}' to Hugging Face ({HF_REPO_ID}).")


if __name__ == "__main__":
    raw_path, orig_name, timestamp = fetch_latest_file()
    rows = convert_to_parquet(raw_path)
    upload_to_hf(orig_name, timestamp, rows)
