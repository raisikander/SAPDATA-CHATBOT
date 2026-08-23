import os
import tempfile
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from langchain_community.document_loaders import TextLoader

from drive.folder_manager import select_folder
from drive.zip_handler import process_zip_recursive

from loaders.loader import (
    load_document,
    SUPPORTED_EXTENSIONS,
)

from metadata.metadata_attacher import attach_metadata


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

load_dotenv()

GOOGLE_ACCOUNT_FILE = os.getenv(
    "GOOGLE_ACCOUNT_FILE"
)

SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly"
]


# --------------------------------------------------
# GOOGLE DRIVE SERVICE
# --------------------------------------------------

def get_drive_service():
    """
    Creates a read-only Google Drive service.

    Google Drive API is used only for:
    - folder traversal
    - file discovery
    - temporary file downloading

    Actual document parsing is handled
    through LangChain document loaders.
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


# --------------------------------------------------
# RECURSIVE FILE DISCOVERY
# --------------------------------------------------

def discover_files_recursive(
    service,
    folder_id: str,
    current_path: str,
):
    """
    Recursively discovers every file inside
    the selected folder.

    There is no fixed folder depth.
    """

    discovered_files = []
    page_token = None

    while True:

        result = service.files().list(
            q=(
                f"'{folder_id}' in parents "
                "and trashed=false"
            ),
            fields=(
                "nextPageToken, "
                "files(id, name, mimeType)"
            ),
            pageToken=page_token,
        ).execute()

        items = result.get(
            "files",
            []
        )

        for item in items:

            item_path = (
                f"{current_path}/{item['name']}"
            )

            # --------------------------------------
            # NESTED FOLDER
            # --------------------------------------

            if (
                item["mimeType"]
                == "application/vnd.google-apps.folder"
            ):

                nested_files = (
                    discover_files_recursive(
                        service=service,
                        folder_id=item["id"],
                        current_path=item_path,
                    )
                )

                discovered_files.extend(
                    nested_files
                )

            # --------------------------------------
            # ACTUAL FILE
            # --------------------------------------

            else:

                discovered_files.append(
                    {
                        "id": item["id"],
                        "name": item["name"],
                        "mime_type": item["mimeType"],
                        "path": item_path,
                    }
                )

        page_token = result.get(
            "nextPageToken"
        )

        if not page_token:
            break

    return discovered_files


# --------------------------------------------------
# DOWNLOAD FILE
# --------------------------------------------------

def download_file(
    service,
    file_id: str,
    destination: Path,
):
    """
    Downloads one Google Drive file temporarily.
    """

    request = service.files().get_media(
        fileId=file_id
    )

    with open(
        destination,
        "wb",
    ) as output_file:

        downloader = MediaIoBaseDownload(
            output_file,
            request,
        )

        done = False

        while not done:
            _, done = downloader.next_chunk()


# --------------------------------------------------
# SUBFOLDER PATH
# --------------------------------------------------

def get_subfolder_path(
    full_path: str,
):
    """
    Example:

    PP/Technical/Forms/file.docx

    becomes:

    Technical/Forms
    """

    parts = Path(
        full_path
    ).parts

    if len(parts) <= 2:
        return ""

    # Remove:
    # first = main folder
    # last = file name
    return "/".join(
        parts[1:-1]
    )


# --------------------------------------------------
# UNKNOWN FILE TYPE DETECTION
# --------------------------------------------------

def detect_unknown_file_type(
    file_path: Path,
):
    """
    Detects actual content type of a file
    having no extension.

    Used mainly for:
    application/octet-stream
    """

    with open(
        file_path,
        "rb",
    ) as file:

        header = file.read(
            32
        )


    # PDF
    if header.startswith(
        b"%PDF"
    ):
        return "PDF"


    # ZIP / modern Office container
    if header.startswith(
        b"PK"
    ):
        return "ZIP_BASED"


    # Old Microsoft Office binary
    if header.startswith(
        bytes.fromhex(
            "D0CF11E0A1B11AE1"
        )
    ):
        return "OLD_OFFICE"


    # PNG
    if header.startswith(
        b"\x89PNG\r\n\x1a\n"
    ):
        return "PNG"


    # JPEG
    if header.startswith(
        b"\xff\xd8\xff"
    ):
        return "JPEG"


    # Try plain text
    try:

        with open(
            file_path,
            "rb",
        ) as file:

            sample = file.read(
                2048
            )

        decoded = sample.decode(
            "utf-8"
        )

        if decoded.strip():
            return "TEXT"

    except UnicodeDecodeError:
        pass


    return "UNKNOWN_BINARY"


# --------------------------------------------------
# LOAD DETECTED TEXT FILE
# --------------------------------------------------

def load_detected_text_file(
    file_path: Path,
):
    """
    Loads a no-extension file when signature
    detection confirms that its content is TEXT.

    LangChain TextLoader is used.
    """

    loader = TextLoader(
        str(file_path),
        encoding="utf-8",
        autodetect_encoding=True,
    )

    return loader.load()


# --------------------------------------------------
# ZIP METADATA
# --------------------------------------------------

def attach_zip_metadata(
    zip_documents,
    folder_name: str,
    outer_zip_path: str,
):
    """
    Groups ZIP documents by original inner file.

    Metadata is attached separately for every
    file inside the ZIP.
    """

    grouped_files = defaultdict(
        list
    )


    # ----------------------------------------------
    # GROUP DOCUMENTS FILE-WISE
    # ----------------------------------------------

    for document in zip_documents:

        inner_file_path = (
            document.metadata.get(
                "file_path"
            )
            or document.metadata.get(
                "full_path"
            )
            or document.metadata.get(
                "file_name"
            )
            or "unknown"
        )

        grouped_files[
            inner_file_path
        ].append(
            document
        )


    enriched_documents = []


    # ----------------------------------------------
    # ATTACH FILE-WISE METADATA
    # ----------------------------------------------

    for (
        inner_file_path,
        file_documents,
    ) in grouped_files.items():

        first_document = (
            file_documents[0]
        )

        inner_file_name = (
            first_document.metadata.get(
                "file_name"
            )
            or Path(
                inner_file_path
            ).name
            or "Unknown File"
        )

        subfolder_path = (
            get_subfolder_path(
                inner_file_path
            )
        )


        file_documents = attach_metadata(
            documents=file_documents,
            folder_name=folder_name,
            subfolder_path=subfolder_path,
            file_name=inner_file_name,
            file_path=inner_file_path,
            from_zip=True,
            zip_path=outer_zip_path,
        )


        # Keep ZIP source information
        for document in file_documents:

            document.metadata[
                "source"
            ] = "google_drive_zip"


        enriched_documents.extend(
            file_documents
        )


    return enriched_documents


# --------------------------------------------------
# LOAD COMPLETE FOLDER BY ID
# --------------------------------------------------

def load_folder_by_id(
    folder_id: str,
    folder_name: str,
):
    """
    Loads one complete SAP main folder.

    Includes:
    - unlimited nested folders
    - normal supported files
    - ZIP files
    - nested ZIP files
    - no-extension text files
    - system metadata
    - dynamic business metadata

    Returns:
        documents
        stats
    """

    print(
        f"\nProcessing Folder: {folder_name}"
    )

    print(
        "Scanning complete folder tree..."
    )


    # --------------------------------------------------
    # DRIVE SERVICE
    # --------------------------------------------------

    service = get_drive_service()


    # --------------------------------------------------
    # DISCOVER ALL FILES
    # --------------------------------------------------

    discovered_files = (
        discover_files_recursive(
            service=service,
            folder_id=folder_id,
            current_path=folder_name,
        )
    )

    print(
        "Drive Items Found:",
        len(discovered_files)
    )


    # --------------------------------------------------
    # STATISTICS
    # --------------------------------------------------

    stats = {

        "folder_name":
            folder_name,

        "files_found":
            len(discovered_files),

        "supported_files":
            0,

        "loaded_files":
            0,

        "failed_files":
            0,

        "unsupported_files":
            0,

        "zip_archives":
            0,

        "zip_supported_files":
            0,

        "zip_loaded_files":
            0,

        "zip_failed_files":
            0,

        "zip_unsupported_files":
            0,

        "detected_text_files":
            0,

        "total_actual_files":
            0,
    }


    # --------------------------------------------------
    # ALL LANGCHAIN DOCUMENTS
    # --------------------------------------------------

    all_documents = []


    # --------------------------------------------------
    # TEMPORARY DOWNLOAD DIRECTORY
    # --------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(
            temp_dir
        )


        # --------------------------------------------------
        # PROCESS EVERY DRIVE FILE
        # --------------------------------------------------

        for index, file_info in enumerate(
            discovered_files,
            start=1,
        ):

            file_name = (
                file_info["name"]
            )

            extension = (
                Path(file_name)
                .suffix
                .lower()
            )

            mime_type = (
                file_info.get(
                    "mime_type",
                    ""
                )
            )


            # ==================================================
            # ZIP FILE
            # ==================================================

            if extension == ".zip":

                local_zip = (
                    temp_path
                    / f"{index}_{file_name}"
                )

                try:

                    # Download ZIP
                    download_file(
                        service=service,
                        file_id=file_info["id"],
                        destination=local_zip,
                    )


                    # Process ZIP + nested ZIP
                    (
                        zip_documents,
                        zip_stats,
                    ) = process_zip_recursive(
                        zip_path=local_zip,
                        logical_path=file_info[
                            "path"
                        ],
                    )


                    # Attach metadata file-wise
                    zip_documents = (
                        attach_zip_metadata(
                            zip_documents=
                                zip_documents,

                            folder_name=
                                folder_name,

                            outer_zip_path=
                                file_info["path"],
                        )
                    )


                    all_documents.extend(
                        zip_documents
                    )


                    # ------------------------------------------
                    # ZIP STATISTICS
                    # ------------------------------------------

                    stats[
                        "zip_archives"
                    ] += (
                        zip_stats[
                            "zip_archives"
                        ]
                    )

                    stats[
                        "zip_supported_files"
                    ] += (
                        zip_stats[
                            "supported_files"
                        ]
                    )

                    stats[
                        "zip_loaded_files"
                    ] += (
                        zip_stats[
                            "loaded_files"
                        ]
                    )

                    stats[
                        "zip_failed_files"
                    ] += (
                        zip_stats[
                            "failed_files"
                        ]
                    )

                    stats[
                        "zip_unsupported_files"
                    ] += (
                        zip_stats[
                            "unsupported_files"
                        ]
                    )


                except Exception as error:

                    stats[
                        "zip_failed_files"
                    ] += 1

                    print(
                        "ZIP PROCESSING ERROR |",
                        type(error).__name__,
                        "|",
                        str(error),
                    )


                continue


            # ==================================================
            # NO-EXTENSION OCTET-STREAM FILE
            # ==================================================

            if (
                not extension
                and mime_type
                == "application/octet-stream"
            ):

                diagnostic_file = (
                    temp_path
                    / f"unknown_{index}"
                )


                try:

                    # ------------------------------------------
                    # DOWNLOAD UNKNOWN FILE
                    # ------------------------------------------

                    download_file(
                        service=service,
                        file_id=file_info["id"],
                        destination=diagnostic_file,
                    )


                    # ------------------------------------------
                    # DETECT ACTUAL TYPE
                    # ------------------------------------------

                    detected_type = (
                        detect_unknown_file_type(
                            diagnostic_file
                        )
                    )


                    # ------------------------------------------
                    # DETECTED AS TEXT
                    # ------------------------------------------

                    if detected_type == "TEXT":

                        # Load using LangChain TextLoader
                        documents = (
                            load_detected_text_file(
                                diagnostic_file
                            )
                        )


                        # File path metadata
                        subfolder_path = (
                            get_subfolder_path(
                                file_info[
                                    "path"
                                ]
                            )
                        )


                        # Attach system + dynamic metadata
                        documents = attach_metadata(
                            documents=documents,

                            folder_name=
                                folder_name,

                            subfolder_path=
                                subfolder_path,

                            file_name=
                                file_name,

                            file_path=
                                file_info["path"],

                            from_zip=
                                False,

                            zip_path=
                                "",
                        )


                        # Add detected format information
                        for document in documents:

                            document.metadata[
                                "detected_file_type"
                            ] = "text"

                            document.metadata[
                                "original_mime_type"
                            ] = mime_type


                        all_documents.extend(
                            documents
                        )


                        stats[
                            "supported_files"
                        ] += 1

                        stats[
                            "loaded_files"
                        ] += 1

                        stats[
                            "detected_text_files"
                        ] += 1


                        print(
                            "No-extension TEXT file "
                            "loaded successfully."
                        )


                        continue


                    # ------------------------------------------
                    # IMAGE → INTENTIONALLY IGNORE
                    # ------------------------------------------

                    elif detected_type in {
                        "PNG",
                        "JPEG",
                    }:

                        stats[
                            "unsupported_files"
                        ] += 1

                        continue


                    # ------------------------------------------
                    # OTHER UNKNOWN FORMAT
                    # ------------------------------------------

                    else:

                        stats[
                            "unsupported_files"
                        ] += 1

                        print(
                            "Unsupported detected type:",
                            detected_type
                        )

                        continue


                except Exception as error:

                    stats[
                        "failed_files"
                    ] += 1

                    print(
                        "UNKNOWN FILE LOAD ERROR |",
                        type(error).__name__,
                        "|",
                        str(error),
                    )

                    continue


            # ==================================================
            # NORMAL UNSUPPORTED FILE
            # ==================================================

            if (
                extension
                not in SUPPORTED_EXTENSIONS
            ):

                # PNG/JPEG/JFIF are intentionally skipped
                stats[
                    "unsupported_files"
                ] += 1

                continue


            # ==================================================
            # NORMAL SUPPORTED FILE
            # ==================================================

            stats[
                "supported_files"
            ] += 1


            # Unique local name avoids
            # same-name collisions
            local_file = (
                temp_path
                / f"{index}_{file_name}"
            )


            try:

                # ------------------------------------------
                # DOWNLOAD NORMAL FILE
                # ------------------------------------------

                download_file(
                    service=service,
                    file_id=file_info["id"],
                    destination=local_file,
                )


                # ------------------------------------------
                # LANGCHAIN DOCUMENT LOADER
                # ------------------------------------------

                documents = (
                    load_document(
                        str(local_file)
                    )
                )


                if not documents:

                    stats[
                        "failed_files"
                    ] += 1

                    continue


                stats[
                    "loaded_files"
                ] += 1


                # ------------------------------------------
                # SUBFOLDER PATH
                # ------------------------------------------

                subfolder_path = (
                    get_subfolder_path(
                        file_info[
                            "path"
                        ]
                    )
                )


                # ------------------------------------------
                # SYSTEM + DYNAMIC METADATA
                # ------------------------------------------

                documents = (
                    attach_metadata(
                        documents=
                            documents,

                        folder_name=
                            folder_name,

                        subfolder_path=
                            subfolder_path,

                        file_name=
                            file_name,

                        file_path=
                            file_info["path"],

                        from_zip=
                            False,

                        zip_path=
                            "",
                    )
                )


                # ------------------------------------------
                # ADD DOCUMENTS
                # ------------------------------------------

                all_documents.extend(
                    documents
                )


            except Exception as error:

                stats[
                    "failed_files"
                ] += 1

                print(
                    "FILE LOAD ERROR |",
                    "Type:",
                    extension,
                    "| Error:",
                    type(error).__name__,
                    "| Message:",
                    str(error),
                )


    # --------------------------------------------------
    # TOTAL ACTUAL FILE COUNT
    # --------------------------------------------------

    normal_actual_files = (
        stats["files_found"]
        - stats["zip_archives"]
    )

    stats[
        "total_actual_files"
    ] = (
        normal_actual_files
        + stats["zip_supported_files"]
        + stats["zip_unsupported_files"]
    )


    # --------------------------------------------------
    # FINAL FOLDER SUMMARY
    # --------------------------------------------------

    print(
        "\n========== FOLDER INGESTION SUMMARY =========="
    )

    print(
        "Folder:",
        folder_name
    )

    print(
        "Drive Items Found:",
        stats[
            "files_found"
        ]
    )

    print(
        "Normal Supported Files:",
        stats[
            "supported_files"
        ]
    )

    print(
        "Normal Successfully Loaded:",
        stats[
            "loaded_files"
        ]
    )

    print(
        "Detected No-Extension Text Files:",
        stats[
            "detected_text_files"
        ]
    )

    print(
        "Normal Failed Files:",
        stats[
            "failed_files"
        ]
    )

    print(
        "Normal Unsupported Files:",
        stats[
            "unsupported_files"
        ]
    )

    print(
        "ZIP Archives Processed:",
        stats[
            "zip_archives"
        ]
    )

    print(
        "Files Inside ZIPs:",
        (
            stats[
                "zip_supported_files"
            ]
            + stats[
                "zip_unsupported_files"
            ]
        )
    )

    print(
        "ZIP Successfully Loaded:",
        stats[
            "zip_loaded_files"
        ]
    )

    print(
        "ZIP Failed Files:",
        stats[
            "zip_failed_files"
        ]
    )

    print(
        "ZIP Unsupported Files:",
        stats[
            "zip_unsupported_files"
        ]
    )

    print(
        "Total Actual Files:",
        stats[
            "total_actual_files"
        ]
    )

    print(
        "Total LangChain Documents:",
        len(all_documents)
    )

    print(
        "=============================================="
    )


    return (
        all_documents,
        stats,
    )


# --------------------------------------------------
# MANUAL USER SELECTION
# --------------------------------------------------

def load_selected_folder():
    """
    Manual testing mode.

    User selects one folder.

    Same load_folder_by_id() function is reused.
    """

    selected_folder = (
        select_folder()
    )


    # User selected Exit
    if selected_folder is None:

        return (
            None,
            [],
            {},
        )


    selected_folder_id = (
        selected_folder[
            "id"
        ]
    )

    selected_folder_name = (
        selected_folder[
            "name"
        ]
    )


    # Reuse main ingestion function
    documents, stats = (
        load_folder_by_id(
            folder_id=
                selected_folder_id,

            folder_name=
                selected_folder_name,
        )
    )


    return (
        selected_folder_name,
        documents,
        stats,
    )