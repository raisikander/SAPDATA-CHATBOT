from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# CHUNK SETTINGS
# --------------------------------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# --------------------------------------------------
# TEXT SPLITTER
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ],
)


# --------------------------------------------------
# CREATE SIMPLE CHUNKS
# --------------------------------------------------

def create_chunks(documents):
    """
    Converts loaded LangChain Documents into
    simple independent chunks.

    Important:
    - Chunking is simple.
    - Original metadata is preserved.
    - Folder/module metadata remains attached.
    - File metadata remains attached.
    - No parent/child hierarchy.
    - No section grouping.
    """

    if not documents:
        return []

    chunks = []

    for document in documents:

        # ------------------------------------------
        # CLEAN DOCUMENT TEXT
        # ------------------------------------------

        text = (
            document.page_content
            or ""
        ).strip()

        if not text:
            continue

        # ------------------------------------------
        # PRESERVE ORIGINAL METADATA
        # ------------------------------------------

        original_metadata = dict(
            document.metadata
            or {}
        )

        # ------------------------------------------
        # SPLIT ONE DOCUMENT
        # ------------------------------------------

        split_texts = (
            text_splitter.split_text(
                text
            )
        )

        # ------------------------------------------
        # CREATE LANGCHAIN CHUNKS
        # ------------------------------------------

        for chunk_index, chunk_text in enumerate(
            split_texts,
            start=1,
        ):

            chunk_text = (
                chunk_text
                or ""
            ).strip()

            if not chunk_text:
                continue

            chunk_metadata = dict(
                original_metadata
            )

            # Only simple chunk information
            chunk_metadata[
                "chunk_index"
            ] = chunk_index

            chunk_metadata[
                "chunk_size"
            ] = len(chunk_text)

            chunk = Document(
                page_content=chunk_text,
                metadata=chunk_metadata,
            )

            chunks.append(
                chunk
            )

    return chunks


# --------------------------------------------------
# CHUNK SUMMARY
# --------------------------------------------------

def print_chunk_summary(chunks):
    """
    Prints a simple folder/file-wise chunk summary.
    """

    if not chunks:

        print(
            "\nNo chunks created."
        )

        return

    print(
        "\n========== CHUNKING SUMMARY =========="
    )

    print(
        "Total Chunks:",
        len(chunks),
    )

    # Track folder/file chunk counts
    summary = {}

    for chunk in chunks:

        metadata = (
            chunk.metadata
            or {}
        )

        folder_name = (
            metadata.get("folder_name")
            or metadata.get("module_name")
            or "Unknown Folder"
        )

        file_name = (
            metadata.get("file_name")
            or "Unknown File"
        )

        key = (
            folder_name,
            file_name,
        )

        summary[key] = (
            summary.get(key, 0)
            + 1
        )

    current_folder = None

    for (
        folder_name,
        file_name,
    ), chunk_count in sorted(
        summary.items()
    ):

        if folder_name != current_folder:

            print(
                "\nFolder:",
                folder_name,
            )

            current_folder = folder_name

        print(
            f"  {file_name}: "
            f"{chunk_count} chunks"
        )

    print(
        "\n======================================"
    )