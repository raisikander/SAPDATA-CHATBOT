import tempfile
import zipfile
from pathlib import Path

from loaders.loader import (
    load_document,
    SUPPORTED_EXTENSIONS,
)


def process_zip_recursive(
    zip_path: Path,
    logical_path: str,
):
    """
    Recursively processes a ZIP file.

    Flow:
    ZIP
      ↓
    Extract
      ↓
    Supported files
      ↓
    LangChain document_loader.py
      ↓
    LangChain Documents

    If another ZIP exists inside the ZIP,
    it is processed recursively.
    """

    documents = []

    stats = {
        "zip_archives": 1,
        "supported_files": 0,
        "loaded_files": 0,
        "failed_files": 0,
        "unsupported_files": 0,
    }

    # Temporary folder for extracted ZIP content
    with tempfile.TemporaryDirectory() as temp_dir:

        extract_dir = Path(temp_dir)

        # ------------------------------------------
        # EXTRACT CURRENT ZIP
        # ------------------------------------------

        try:

            with zipfile.ZipFile(
                zip_path,
                "r",
            ) as archive:

                archive.extractall(
                    extract_dir
                )

        except Exception as error:

            stats["failed_files"] += 1

            print(
                "ZIP EXTRACTION ERROR |",
                type(error).__name__,
                "|",
                str(error),
            )

            return documents, stats


        # ------------------------------------------
        # SCAN EVERYTHING INSIDE ZIP
        # ------------------------------------------

        for item in sorted(
            extract_dir.rglob("*")
        ):

            # Ignore folders
            if not item.is_file():
                continue

            relative_path = (
                item.relative_to(
                    extract_dir
                ).as_posix()
            )

            complete_path = (
                f"{logical_path}/"
                f"{relative_path}"
            )

            extension = (
                item.suffix.lower()
            )


            # --------------------------------------
            # NESTED ZIP
            # --------------------------------------

            if extension == ".zip":

                (
                    nested_documents,
                    nested_stats,
                ) = process_zip_recursive(
                    zip_path=item,
                    logical_path=complete_path,
                )

                # Add nested LangChain Documents
                documents.extend(
                    nested_documents
                )

                # Add nested ZIP statistics
                for key in stats:

                    stats[key] += (
                        nested_stats[key]
                    )

                continue


            # --------------------------------------
            # UNSUPPORTED FILE
            # --------------------------------------

            if extension not in SUPPORTED_EXTENSIONS:

                stats[
                    "unsupported_files"
                ] += 1

                continue


            # Supported file found
            stats[
                "supported_files"
            ] += 1


            # --------------------------------------
            # LOAD USING LANGCHAIN
            # --------------------------------------

            try:

                loaded_documents = (
                    load_document(
                        str(item)
                    )
                )

                if not loaded_documents:

                    stats[
                        "failed_files"
                    ] += 1

                    continue


                stats[
                    "loaded_files"
                ] += 1


                # ----------------------------------
                # ADD ZIP SOURCE INFORMATION
                # ----------------------------------

                for document in loaded_documents:

                    document.metadata.update(
                        {
                            # File came from ZIP
                            "from_zip": True,

                            # Full logical ZIP path
                            "zip_path": logical_path,

                            # Original extracted file name
                            "file_name": item.name,

                            # Complete path including ZIP structure
                            "file_path": complete_path,

                            # Keep ZIP source clearly identified
                            "source": "google_drive_zip",
                        }
                    )


                documents.extend(
                    loaded_documents
                )


            except Exception as error:

                stats[
                    "failed_files"
                ] += 1

                print(
                    "ZIP LOAD ERROR |",
                    "Type:",
                    extension,
                    "| Error:",
                    type(error).__name__,
                    "| Message:",
                    str(error),
                )


    return (
        documents,
        stats,
    )