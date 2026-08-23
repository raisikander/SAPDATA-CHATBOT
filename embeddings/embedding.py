from langchain_huggingface import HuggingFaceEmbeddings


# --------------------------------------------------
# EMBEDDING MODEL
# --------------------------------------------------

# Lightweight local embedding model.
# No API key is required.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """
    Creates and returns the LangChain
    HuggingFace embedding model.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,

        # Normalize vectors for similarity search later
        encode_kwargs={
            "normalize_embeddings": True
        },
    )

    return embeddings


def create_embeddings(chunks):
    """
    Creates embeddings for all LangChain chunks.

    Each chunk already contains:
    - original text
    - folder metadata
    - file metadata
    - subfolder metadata
    - ZIP information when applicable

    Returns:
        embeddings_list
    """

    # Create embedding model
    embedding_model = get_embedding_model()

    # Get text from every LangChain chunk
    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    # Generate one vector for every chunk
    embeddings_list = (
        embedding_model.embed_documents(
            texts
        )
    )

    return embeddings_list