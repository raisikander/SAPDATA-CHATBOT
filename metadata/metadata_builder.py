from pathlib import Path

from langchain_core.documents import Document

from metadata.metadata_extractor import (
    extract_business_metadata,
    get_metadata_lines,
)


# ==================================================
# CLEAN DOCUMENT CONTENT
# ==================================================

def remove_metadata_lines_from_content(
    documents: list[Document],
    metadata_lines: set[str],
) -> list[Document]:
    """
    Removes only the exact structured metadata
    lines already extracted from the file.

    Important:

    Standalone title/document heading remains.

    Tables remain.

    Overview remains.

    Process remains.

    Functional/Technical content remains.

    Only recognized Field:Value metadata lines
    are removed from page_content.
    """

    if not metadata_lines:
        return documents

    for document in documents:

        if not document.page_content:
            continue

        cleaned_lines = []

        for line in document.page_content.splitlines():

            stripped_line = line.strip()

            # Skip only exact metadata lines
            if stripped_line in metadata_lines:
                continue

            # Keep everything else exactly as content
            cleaned_lines.append(
                line
            )

        document.page_content = (
            "\n".join(
                cleaned_lines
            ).strip()
        )

    return documents


# ==================================================
# ATTACH FILE METADATA
# ==================================================

def attach_metadata(
    documents: list[Document],
    folder_name: str = "",
    subfolder_path: str = "",
    file_name: str = "",
    file_path: str = "",
    from_zip: bool = False,
    zip_path: str = "",
) -> list[Document]:
    """
    Final file metadata builder.

    Flow:

    Actual Drive File
        ↓
    System Metadata
        - folder_name
        - subfolder_path
        - file_name
        - file_type
        - file_path
        - source
        - from_zip
        - zip_path

        +

    Structured File Metadata
        - Company Name
        - Project Name
        - WRICEF ID
        - Module
        - Object Type
        - T-Code
        - any other actual Field:Value data

        ↓
    Attach metadata to every LangChain Document

        ↓
    Remove only those metadata lines
    from document page_content

        ↓
    Remaining actual body content
    goes to chunking + embeddings
    """

    # --------------------------------------------------
    # EMPTY DOCUMENT LIST
    # --------------------------------------------------

    if not documents:
        return []


    # ==================================================
    # FILE TYPE
    # ==================================================

    file_type = ""

    if file_name:

        file_type = (
            Path(file_name)
            .suffix
            .lower()
            .replace(".", "")
        )


    # ==================================================
    # EXTRACT DYNAMIC FILE METADATA
    # ==================================================

    business_metadata = (
        extract_business_metadata(
            documents
        )
    )


    # ==================================================
    # FIND EXACT METADATA LINES
    # ==================================================

    metadata_lines = (
        get_metadata_lines(
            documents
        )
    )


    # ==================================================
    # SYSTEM METADATA
    # ==================================================

    system_metadata = {
        "folder_name":
            folder_name,

        "subfolder_path":
            subfolder_path,

        "file_name":
            file_name,

        "file_type":
            file_type,

        "file_path":
            file_path,

        "source":
            (
                "google_drive_zip"
                if from_zip
                else "google_drive"
            ),

        "from_zip":
            from_zip,

        "zip_path":
            zip_path,
    }


    # ==================================================
    # ATTACH METADATA TO EVERY DOCUMENT
    # ==================================================

    for document in documents:

        # ----------------------------------------------
        # SYSTEM METADATA
        # ----------------------------------------------

        document.metadata.update(
            system_metadata
        )


        # ----------------------------------------------
        # DYNAMIC FILE METADATA
        # ----------------------------------------------

        document.metadata.update(
            business_metadata
        )


    # ==================================================
    # REMOVE METADATA LINES FROM BODY CONTENT
    # ==================================================

    documents = (
        remove_metadata_lines_from_content(
            documents=documents,
            metadata_lines=metadata_lines,
        )
    )


    # ==================================================
    # REMOVE EMPTY DOCUMENTS
    # ==================================================
    #
    # Agar kisi page/document mein sirf metadata hi
    # tha aur metadata remove hone ke baad content empty
    # ho gaya, us empty document ko embeddings mein
    # bhejne ki zaroorat nahi.
    # ==================================================

    final_documents = []

    for document in documents:

        if (
            document.page_content
            and document.page_content.strip()
        ):

            final_documents.append(
                document
            )


    return final_documents