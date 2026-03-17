import os
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from utils.logger import get_logger

logger = get_logger("gdrive_api")

SCOPES = ["https://www.googleapis.com/auth/drive"]
CREDENTIALS_FILE = "credentials/credentials.json"
TOKEN_FILE = "credentials/token.json"


def get_drive_service():
    """Инициализация клиента Google Drive через OAuth 2.0 (пользовательский аккаунт)."""
    creds = None

    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                logger.error(
                    f"[ERROR]: Файл {CREDENTIALS_FILE} не найден! Скачайте OAuth Client ID из Google Cloud."
                )
                return None

            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())

    try:
        service = build("drive", "v3", credentials=creds)
        return service
    except Exception as e:
        logger.error(f"Ошибка авторизации Google Drive: {e}")
        return None


def upload_to_gdrive(file_paths: list[str], folder_id: str = None) -> dict[str, str]:
    """
    Загружает список файлов на Google Диск.
    """
    service = get_drive_service()
    if not service:
        return {}

    uploaded_files = {}

    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"Файл не найден, пропускаем загрузку: {file_path}")
            continue

        file_name = os.path.basename(file_path)
        file_metadata = {"name": file_name}

        if folder_id:
            file_metadata["parents"] = [folder_id]

        try:
            mimetype = "text/csv" if file_path.endswith(".csv") else "text/markdown"
            if file_path.endswith(".json"):
                mimetype = "application/json"
            elif file_path.endswith(".ipynb"):
                mimetype = "application/x-ipynb+json"

            media = MediaFileUpload(file_path, mimetype=mimetype, resumable=True)

            logger.info(f"Загрузка {file_name} на Google Drive...")
            file = (
                service.files()
                .create(body=file_metadata, media_body=media, fields="id, webViewLink")
                .execute()
            )

            file_id = file.get("id")
            link = file.get("webViewLink")

            service.permissions().create(
                fileId=file_id, body={"type": "anyone", "role": "reader"}
            ).execute()

            uploaded_files[file_path] = link
            logger.info(f"Успешно загружено: {link}")

        except Exception as e:
            logger.error(f"Ошибка загрузки {file_name}: {e}")

    return uploaded_files
