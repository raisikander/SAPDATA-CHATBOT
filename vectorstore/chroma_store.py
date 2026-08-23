from datetime import date, datetime

from langchain_chroma import Chroma

from embeddings.embedding import get_embedding_model


# ==================================================
# CHROMA SETTINGS
# ==================================================

PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "sap_documents"

# Chroma ki current max batch limit se safely neeche.
BATCH_SIZE = 5000


# ==================================================
# METADATA CLEANER
# ==================================================

def clean_metadata_value(value):
    """
    Converts metadata values into
    Chroma-supported types.

    Normal values:
        str
        int
        float
        bool
        None

    datetime/date:
        ISO string

    Complex values:
        safely converted into supported values.
    """

    if value is None:
        return None

    # --------------------------------------------------
    # BASIC TYPES
    # --------------------------------------------------

    if isinstance(
        value,
        (str, int, float, bool),
    ):
        return value


    # --------------------------------------------------
    # DATE / DATETIME
    # --------------------------------------------------

    if isinstance(
        value,
        (datetime, date),
    ):
        return value.isoformat()


    # --------------------------------------------------
    # LIST
    # --------------------------------------------------

    if isinstance(value, list):

        return [
            clean_metadata_value(item)
            for item in value
        ]


    # --------------------------------------------------
    # OTHER COMPLEX OBJECTS
    # --------------------------------------------------

    return str(value)


# ==================================================
# CLEAN CHUNK METADATA
# ==================================================

def clean_chunk_metadata(chunks):
    """
    Cleans metadata of every LangChain chunk
    before storing it inside ChromaDB.

    Each chunk keeps its:

    - folder_name
    - subfolder_path
    - file_name
    - file_type
    - file_path
    - business/file metadata
    - section_name
    - ZIP information

    and any other dynamic metadata.
    """

    for chunk in chunks:

        cleaned_metadata = {}

        for key, value in (
            chunk.metadata.items()
        ):

            cleaned_metadata[key] = (
                clean_metadata_value(
                    value
                )
            )

        chunk.metadata = (
            cleaned_metadata
        )

    return chunks


# ==================================================
# CREATE / LOAD VECTOR STORE
# ==================================================

def get_vector_store():
    """
    Creates or loads the persistent
    SAP Chroma vector store.

    Embedding model is automatically used
    for both:

    - storing document chunks
    - similarity search queries
    """

    embedding_model = (
        get_embedding_model()
    )

    vector_store = Chroma(
        collection_name=
            COLLECTION_NAME,

        embedding_function=
            embedding_model,

        persist_directory=
            PERSIST_DIRECTORY,
    )

    return vector_store


# ==================================================
# STORE CHUNKS
# ==================================================

def store_chunks(chunks):
    """
    Stores all document chunks inside ChromaDB
    using safe batches.

    Flow:

    Meaningful Chunk
        ↓
    Clean Metadata
        ↓
    Embedding generated from page_content
        ↓
    Chunk + Metadata + Embedding
        ↓
    ChromaDB

    Every chunk keeps the relationship between:

    File
        ↓
    File Metadata
        ↓
    Section
        ↓
    Content
        ↓
    Embedding

    Batching prevents Chroma's maximum
    batch-size error.
    """

    # --------------------------------------------------
    # NO CHUNKS
    # --------------------------------------------------

    if not chunks:

        print(
            "No chunks available to store."
        )

        return 0


    # ==================================================
    # CLEAN METADATA
    # ==================================================

    chunks = clean_chunk_metadata(
        chunks
    )


    # ==================================================
    # LOAD / CREATE CHROMA
    # ==================================================

    vector_store = (
        get_vector_store()
    )


    # ==================================================
    # STORE IN SAFE BATCHES
    # ==================================================

    total_chunks = len(chunks)

    total_stored = 0

    total_batches = (
        total_chunks
        + BATCH_SIZE
        - 1
    ) // BATCH_SIZE


    print(
        f"Total Chunks to Store: "
        f"{total_chunks}"
    )

    print(
        f"Batch Size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Total Batches: "
        f"{total_batches}"
    )


    for batch_number, start in enumerate(
        range(
            0,
            total_chunks,
            BATCH_SIZE,
        ),
        start=1,
    ):

        end = min(
            start + BATCH_SIZE,
            total_chunks,
        )

        batch = chunks[
            start:end
        ]


        print(
            f"Storing Batch "
            f"{batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )


        # --------------------------------------------------
        # GENERATE EMBEDDINGS + STORE
        # --------------------------------------------------
        #
        # LangChain Chroma automatically generates
        # embeddings from chunk.page_content using
        # get_embedding_model().
        # --------------------------------------------------

        vector_store.add_documents(
            documents=batch
        )


        total_stored += len(
            batch
        )


        print(
            f"Stored: "
            f"{total_stored}/{total_chunks}"
        )


    # ==================================================
    # COMPLETE
    # ==================================================

    print(
        "All chunks stored successfully "
        "in ChromaDB."
    )

    return total_stored