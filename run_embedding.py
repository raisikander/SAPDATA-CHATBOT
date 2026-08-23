from drive.folder_manager import list_main_folders
from drive.file_downloader import load_folder_by_id

from chunking.text_splitter import create_chunks
from vectorstore.chroma_store import store_chunks


def run_all_embeddings():
    """
    Processes all main SAP folders one by one.

    Final flow:

    Main Folder
        ↓
    Recursive files / subfolders / ZIP files
        ↓
    LangChain Documents
        ↓
    File metadata already attached
        ↓
    Structure-aware meaningful chunks
        ↓
    Embeddings
        ↓
    ChromaDB
    """

    # Get all main folders
    folders = list_main_folders()

    print(
        "\n========== EMBEDDING PROCESS STARTED =========="
    )

    total_folders = len(folders)
    total_documents = 0
    total_chunks = 0

    # --------------------------------------------------
    # PROCESS EVERY MAIN SAP FOLDER
    # --------------------------------------------------

    for index, folder in enumerate(
        folders,
        start=1,
    ):

        folder_id = folder["id"]
        folder_name = folder["name"]

        print(
            f"\n[{index}/{total_folders}] "
            f"Processing Folder: {folder_name}"
        )


        # --------------------------------------------------
        # LOAD COMPLETE FOLDER
        # --------------------------------------------------
        #
        # This should already return documents with:
        #
        # folder_name
        # subfolder_path
        # file_name
        # file_type
        # file_path
        # dynamic file metadata
        #
        # attached by metadata_builder.
        # --------------------------------------------------

        documents, stats = load_folder_by_id(
            folder_id=folder_id,
            folder_name=folder_name,
        )

        document_count = len(
            documents
        )

        total_documents += (
            document_count
        )

        print(
            "LangChain Documents:",
            document_count
        )


        # --------------------------------------------------
        # SKIP EMPTY FOLDER
        # --------------------------------------------------

        if not documents:

            print(
                "No documents found. "
                "Skipping folder."
            )

            continue


        # --------------------------------------------------
        # CREATE STRUCTURE-AWARE CHUNKS
        # --------------------------------------------------
        #
        # Example:
        #
        # Overview + content
        # Business Process + content
        # Technical Details + content
        #
        # Each chunk preserves:
        #
        # original file metadata
        # +
        # section_name
        # --------------------------------------------------

        chunks = create_chunks(
            documents
        )

        print(
            "Meaningful Chunks Created:",
            len(chunks)
        )


        # --------------------------------------------------
        # STORE CHUNKS
        # --------------------------------------------------
        #
        # Chroma:
        #
        # page_content
        #     -> embedding
        #
        # chunk.metadata
        #     -> file identity + metadata + section
        # --------------------------------------------------

        stored_count = store_chunks(
            chunks
        )

        total_chunks += (
            stored_count
        )

        print(
            "Chunks Stored:",
            stored_count
        )

        print(
            f"Folder '{folder_name}' "
            "embedded successfully!"
        )


    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print(
        "\n========== EMBEDDING SUMMARY =========="
    )

    print(
        "Folders Processed:",
        total_folders
    )

    print(
        "LangChain Documents Processed:",
        total_documents
    )

    print(
        "Total Meaningful Chunks Stored:",
        total_chunks
    )

    print(
        "Chroma Database:",
        "./chroma_db"
    )

    print(
        "=======================================\n"
    )


if __name__ == "__main__":
    run_all_embeddings()