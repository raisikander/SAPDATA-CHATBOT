import os

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build


# Load values from .env
load_dotenv()

# Main Google Drive folder containing all SAP folders
ROOT_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID")

# Google service account JSON path
GOOGLE_ACCOUNT_FILE = os.getenv("GOOGLE_ACCOUNT_FILE")

# Read-only Drive permission
SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly"
]


def get_drive_service():
    """
    Creates a read-only Google Drive service.
    """

    credentials = (
        service_account.Credentials.from_service_account_file(
            GOOGLE_ACCOUNT_FILE,
            scopes=SCOPES,
        )
    )

    return build(
        "drive",
        "v3",
        credentials=credentials,
        cache_discovery=False,
    )


def list_main_folders():
    """
    Gets only first-level folders from the main Drive folder
    and sorts them alphabetically.
    """

    service = get_drive_service()

    folders = []
    page_token = None

    while True:

        result = service.files().list(
            q=(
                f"'{ROOT_FOLDER_ID}' in parents "
                "and mimeType='application/vnd.google-apps.folder' "
                "and trashed=false"
            ),
            fields="nextPageToken, files(id, name)",
            pageToken=page_token,
        ).execute()

        folders.extend(
            result.get("files", [])
        )

        page_token = result.get(
            "nextPageToken"
        )

        if not page_token:
            break

    # Sort folder names alphabetically
    folders.sort(
        key=lambda folder: folder["name"].lower()
    )

    return folders


def select_folder():
    """
    Shows available folders and lets the user select one.

    Returns:
        {
            "id": "...",
            "name": "..."
        }
    """

    folders = list_main_folders()

    if not folders:
        raise ValueError(
            "No folders found in Google Drive."
        )

    print("\n========== AVAILABLE FOLDERS ==========")

    for index, folder in enumerate(
        folders,
        start=1,
    ):
        print(
            f"{index}. {folder['name']}"
        )

    print("=======================================\n")

    while True:

        choice = input(
            "Select Folder Number: "
        ).strip()

        try:

            selected_index = int(choice) - 1

            if 0 <= selected_index < len(folders):
                break

        except ValueError:
            pass

        print(
            "Invalid selection. Please try again."
        )

    selected_folder = folders[
        selected_index
    ]

    print(
        "\nSelected Folder:",
        selected_folder["name"]
    )

    return selected_folder