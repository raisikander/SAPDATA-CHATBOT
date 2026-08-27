import re
from collections import Counter
from functools import lru_cache

from vectorstore.chroma_store import get_vector_store


# ==================================================
# SETTINGS
# ==================================================

# Final chunks returned to RAG
DEFAULT_TOP_K = 7

# MMR first fetches a larger candidate pool
MMR_FETCH_K = 20

# Balance relevance and diversity
MMR_LAMBDA = 0.75


# ==================================================
# NORMALIZATION
# ==================================================

def normalize_text(value) -> str:
    """
    Normalizes text for comparison.
    """

    if value is None:
        return ""

    value = str(value).strip().lower()

    value = re.sub(
        r"[_\\/]+",
        " ",
        value,
    )

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip()


def normalize_folder_name(
    folder_name: str,
) -> str:
    """
    Keeps module/folder names consistent
    with Chroma metadata.
    """

    return str(
        folder_name
        or ""
    ).strip().upper()


# ==================================================
# METADATA CLEANUP
# ==================================================

INTERNAL_METADATA_KEYS = {
    "page",
    "page_label",
    "total_pages",
    "start_index",
    "chunk_index",
    "chunk_size",
}


def clean_metadata(
    metadata: dict,
):
    """
    Removes internal chunk information when
    metadata is shown to the user/LLM.
    """

    if not metadata:
        return {}

    return {
        key: value
        for key, value in metadata.items()
        if (
            key not in INTERNAL_METADATA_KEYS
            and value not in (
                None,
                "",
                [],
                {},
            )
        )
    }


# ==================================================
# MODULE CATALOGUE
# ==================================================

@lru_cache(maxsize=32)
def get_module_catalogue(
    folder_name: str,
):
    """
    Loads metadata for one selected SAP module.

    This is used for:
    - file inventory
    - explicit file matching
    - metadata questions

    It is NOT used as document answer context.
    Actual RAG answers come from retrieved chunks.
    """

    folder_name = normalize_folder_name(
        folder_name
    )

    vector_store = get_vector_store()

    result = vector_store.get(
        where={
            "folder_name": {
                "$eq": folder_name
            }
        },
        include=[
            "metadatas"
        ],
    )

    return tuple(
        dict(metadata)
        for metadata in result.get(
            "metadatas",
            [],
        )
        if metadata
    )


def clear_retriever_cache():
    """
    Clear cached module metadata after
    rebuilding ChromaDB in the same process.
    """

    get_module_catalogue.cache_clear()


# ==================================================
# FILE METADATA / INVENTORY
# ==================================================

def get_folder_metadata(
    folder_name: str,
):
    """
    Returns one metadata record per unique file
    inside the selected module.
    """

    metadatas = get_module_catalogue(
        folder_name
    )

    files = []
    seen = set()

    for metadata in metadatas:

        key = (
            metadata.get("file_path")
            or metadata.get("file_name")
        )

        if not key:
            continue

        normalized_key = normalize_text(
            key
        )

        if normalized_key in seen:
            continue

        seen.add(
            normalized_key
        )

        files.append(
            clean_metadata(
                metadata
            )
        )

    files.sort(
        key=lambda item: normalize_text(
            item.get("file_path")
            or item.get("file_name")
        )
    )

    return files


def get_folder_inventory(
    folder_name: str,
):
    """
    Builds file inventory for one module.
    """

    files = get_folder_metadata(
        folder_name
    )

    type_counter = Counter()
    subfolder_counter = Counter()

    for metadata in files:

        file_type = str(
            metadata.get(
                "file_type",
                "",
            )
        ).strip().lower().lstrip(".")

        if file_type:
            type_counter[file_type] += 1

        subfolder = str(
            metadata.get(
                "subfolder_path",
                "",
            )
            or ""
        ).strip()

        if subfolder:
            subfolder_counter[
                subfolder
            ] += 1

    return {
        "folder_name":
            normalize_folder_name(
                folder_name
            ),

        "total_files":
            len(files),

        "file_type_counts":
            dict(type_counter),

        "subfolder_counts":
            dict(subfolder_counter),

        "files":
            files,
    }


def build_inventory_context(
    folder_name: str,
):
    """
    Converts module inventory into text
    for inventory-related questions.
    """

    inventory = get_folder_inventory(
        folder_name
    )

    lines = [
        f"Selected Module: "
        f"{inventory['folder_name']}",

        f"Total Files: "
        f"{inventory['total_files']}",
    ]

    counts = inventory[
        "file_type_counts"
    ]

    if counts:

        lines.append(
            "File Type Counts:"
        )

        for file_type, count in sorted(
            counts.items()
        ):
            lines.append(
                f"- {file_type.upper()}: {count}"
            )

    if inventory["files"]:

        lines.append(
            "Files:"
        )

        for index, metadata in enumerate(
            inventory["files"],
            start=1,
        ):

            file_name = metadata.get(
                "file_name",
                "Unknown File",
            )

            file_type = metadata.get(
                "file_type",
                "",
            )

            subfolder = metadata.get(
                "subfolder_path",
                "",
            )

            line = (
                f"{index}. {file_name}"
            )

            if file_type:
                line += (
                    f" [{str(file_type).upper()}]"
                )

            if subfolder:
                line += (
                    f" | Subfolder: {subfolder}"
                )

            lines.append(
                line
            )

    return "\n".join(
        lines
    )


# ==================================================
# EXPLICIT FILE MATCHING
# ==================================================

def get_file_stem(
    file_name: str,
):
    """
    Removes extension from file name.
    """

    return re.sub(
        r"\.[a-zA-Z0-9]+$",
        "",
        str(
            file_name
            or ""
        ).strip(),
    )


def file_match_score(
    question: str,
    metadata: dict,
):
    """
    Detects whether user explicitly mentioned
    a particular file.
    """

    question_text = normalize_text(
        question
    )

    file_name = normalize_text(
        metadata.get(
            "file_name"
        )
    )

    file_stem = normalize_text(
        get_file_stem(
            metadata.get(
                "file_name"
            )
        )
    )

    file_path = normalize_text(
        metadata.get(
            "file_path"
        )
    )

    score = 0

    if (
        file_name
        and file_name in question_text
    ):
        score += 150

    if (
        file_stem
        and len(file_stem) >= 3
        and file_stem in question_text
    ):
        score += 120

    if (
        file_path
        and file_path in question_text
    ):
        score += 100

    return score


def find_explicit_files(
    question: str,
    folder_name: str,
):
    """
    Finds explicitly mentioned files
    inside the selected module.
    """

    files = get_folder_metadata(
        folder_name
    )

    scored = []

    for metadata in files:

        score = file_match_score(
            question,
            metadata,
        )

        if score > 0:

            scored.append(
                (
                    score,
                    metadata,
                )
            )

    if not scored:
        return []

    scored.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    best_score = scored[0][0]

    return [
        metadata
        for score, metadata in scored
        if score == best_score
    ]


# ==================================================
# METADATA QUESTIONS
# ==================================================

def get_requested_metadata_keys(
    question: str,
    metadata: dict,
):
    """
    Detects which metadata fields the
    user is asking for.
    """

    question_text = normalize_text(
        question
    )

    if any(
        phrase in question_text
        for phrase in {
            "complete metadata",
            "all metadata",
            "full metadata",
            "file metadata",
            "complete file metadata",
        }
    ):
        return None

    requested = set()

    aliases = {
        "file name": "file_name",
        "file type": "file_type",
        "file path": "file_path",
        "subfolder": "subfolder_path",

        "wricef": "wricef_id",
        "wricef id": "wricef_id",

        "object type": "object_type",

        "t code": "t_code",
        "tcode": "t_code",
        "transaction code": "t_code",

        "module": "module_name",
        "project code": "project_code",
        "program": "program",
        "complexity": "complexity",
        "form": "form",
        "version": "version",
        "status": "status",
        "owner": "owner",

        "company": "company_name",
        "company name": "company_name",

        "project name": "project_name",
    }

    for phrase, key in aliases.items():

        if (
            phrase in question_text
            and key in metadata
        ):
            requested.add(
                key
            )

    for key in metadata:

        readable = normalize_text(
            key.replace(
                "_",
                " ",
            )
        )

        if (
            readable
            and readable in question_text
        ):
            requested.add(
                key
            )

    return requested


def reduce_metadata_for_question(
    question: str,
    metadata: dict,
):
    """
    Returns only metadata relevant to
    the current question.
    """

    requested = (
        get_requested_metadata_keys(
            question,
            metadata,
        )
    )

    if requested is None:
        return metadata

    if requested:

        result = {}

        if metadata.get(
            "file_name"
        ):
            result[
                "file_name"
            ] = metadata[
                "file_name"
            ]

        for key in requested:

            if key in metadata:
                result[key] = (
                    metadata[key]
                )

        return result

    return {
        key: metadata.get(key)
        for key in (
            "file_name",
            "file_type",
            "subfolder_path",
        )
        if metadata.get(key)
    }


def get_relevant_metadata(
    question: str,
    folder_name: str,
):
    """
    Returns metadata only when a file is
    explicitly identified.

    Normal content questions should use
    vector retrieval instead.
    """

    explicit_files = find_explicit_files(
        question,
        folder_name,
    )

    if not explicit_files:
        return []

    return [
        reduce_metadata_for_question(
            question,
            metadata,
        )
        for metadata in explicit_files
    ]


def build_metadata_context(
    metadata_list,
):
    """
    Converts metadata results into text.
    """

    sections = []

    for index, metadata in enumerate(
        metadata_list,
        start=1,
    ):

        lines = [
            f"FILE {index}"
        ]

        for key, value in metadata.items():

            lines.append(
                f"{key.replace('_', ' ').title()}: "
                f"{value}"
            )

        sections.append(
            "\n".join(
                lines
            )
        )

    return "\n\n".join(
        sections
    )


# ==================================================
# CHUNK DEDUPLICATION
# ==================================================

def deduplicate_documents(
    documents,
):
    """
    Removes duplicate retrieved chunks.

    Simple chunk identity:
    file + chunk index + content
    """

    final = []
    seen = set()

    for document in documents:

        metadata = (
            document.metadata
            or {}
        )

        key = (
            normalize_text(
                metadata.get(
                    "file_path"
                )
                or metadata.get(
                    "file_name"
                )
            ),

            metadata.get(
                "chunk_index"
            ),

            document.page_content.strip(),
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        final.append(
            document
        )

    return final


# ==================================================
# SIMPLE CHUNK RETRIEVAL
# ==================================================

def get_relevant_documents(
    question: str,
    folder_name: str,
    k: int = DEFAULT_TOP_K,
):
    """
    FINAL SIMPLE CHUNK-FIRST RETRIEVAL.

    Every call performs fresh retrieval.

    Flow:

        Current Question
              ↓
        Selected Module
              ↓
        Chroma MMR Search
              ↓
        Fresh Relevant Chunks
              ↓
        Deduplicate
              ↓
        Top-K Chunks
              ↓
        RAG

    IMPORTANT:

    - No parent/child hierarchy.
    - No section expansion.
    - No whole-file loading.
    - No top-file second retrieval.
    - No previous query's chunks are reused.
    - folder_name strictly isolates modules.
    """

    question = str(
        question
        or ""
    ).strip()

    folder_name = normalize_folder_name(
        folder_name
    )

    if not question:
        return []

    if not folder_name:
        return []

    vector_store = get_vector_store()

    # --------------------------------------------------
    # CHECK FOR EXPLICIT FILE
    # --------------------------------------------------

    explicit_files = find_explicit_files(
        question,
        folder_name,
    )

    # --------------------------------------------------
    # EXPLICIT FILE SEARCH
    # --------------------------------------------------

    if explicit_files:

        file_paths = [
            metadata.get(
                "file_path"
            )
            for metadata in explicit_files
            if metadata.get(
                "file_path"
            )
        ]

        # If exactly one file was identified,
        # search only its chunks.
        if len(file_paths) == 1:

            documents = (
                vector_store
                .max_marginal_relevance_search(
                    query=question,

                    k=k,

                    fetch_k=max(
                        MMR_FETCH_K,
                        k * 3,
                    ),

                    lambda_mult=
                        MMR_LAMBDA,

                    filter={
                        "$and": [
                            {
                                "folder_name": {
                                    "$eq":
                                        folder_name
                                }
                            },
                            {
                                "file_path": {
                                    "$eq":
                                        file_paths[0]
                                }
                            },
                        ]
                    },
                )
            )

            return (
                deduplicate_documents(
                    documents
                )[:k]
            )

    # --------------------------------------------------
    # NORMAL MODULE-WIDE SEARCH
    # --------------------------------------------------

    documents = (
        vector_store
        .max_marginal_relevance_search(
            query=question,

            k=k,

            fetch_k=max(
                MMR_FETCH_K,
                k * 3,
            ),

            lambda_mult=
                MMR_LAMBDA,

            filter={
                "folder_name": {
                    "$eq":
                        folder_name
                }
            },
        )
    )

    documents = (
        deduplicate_documents(
            documents
        )
    )

    return documents[:k]


# ==================================================
# SOURCE INFORMATION
# ==================================================

def get_source_information(
    documents,
):
    """
    Returns unique source files represented
    by retrieved chunks.
    """

    sources = []
    seen = set()

    for document in documents:

        metadata = (
            document.metadata
            or {}
        )

        key = (
            metadata.get(
                "file_path"
            )
            or metadata.get(
                "file_name"
            )
        )

        if not key:
            continue

        normalized_key = normalize_text(
            key
        )

        if normalized_key in seen:
            continue

        seen.add(
            normalized_key
        )

        sources.append(
            {
                "folder_name":
                    metadata.get(
                        "folder_name"
                    ),

                "subfolder_path":
                    metadata.get(
                        "subfolder_path"
                    ),

                "file_name":
                    metadata.get(
                        "file_name"
                    ),

                "file_type":
                    metadata.get(
                        "file_type"
                    ),

                "file_path":
                    metadata.get(
                        "file_path"
                    ),

                "document_type":
                    metadata.get(
                        "document_type"
                    ),

                "from_zip":
                    metadata.get(
                        "from_zip",
                        False,
                    ),

                "zip_path":
                    metadata.get(
                        "zip_path"
                    ),
            }
        )

    return sources


def get_metadata_sources(
    metadata_list,
):
    """
    Creates source information from
    metadata-only results.
    """

    sources = []
    seen = set()

    for metadata in metadata_list:

        key = (
            metadata.get(
                "file_path"
            )
            or metadata.get(
                "file_name"
            )
        )

        if not key:
            continue

        normalized_key = normalize_text(
            key
        )

        if normalized_key in seen:
            continue

        seen.add(
            normalized_key
        )

        sources.append(
            {
                "folder_name":
                    metadata.get(
                        "folder_name"
                    ),

                "subfolder_path":
                    metadata.get(
                        "subfolder_path"
                    ),

                "file_name":
                    metadata.get(
                        "file_name"
                    ),

                "file_type":
                    metadata.get(
                        "file_type"
                    ),

                "file_path":
                    metadata.get(
                        "file_path"
                    ),

                "document_type":
                    metadata.get(
                        "document_type"
                    ),

                "from_zip":
                    metadata.get(
                        "from_zip",
                        False,
                    ),

                "zip_path":
                    metadata.get(
                        "zip_path"
                    ),
            }
        )

    return sources