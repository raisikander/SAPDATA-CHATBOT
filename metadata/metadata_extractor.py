import re

from langchain_core.documents import Document


# ==================================================
# COMMON FIELD ALIASES
# ==================================================
#
# Fixed schema nahi hai.
# Sirf common SAP fields ke different names
# ko consistent metadata key deta hai.
# ==================================================

ALIASES = {
    "wricef": "wricef_id",
    "wricef id": "wricef_id",
    "wricef no": "wricef_id",
    "wricef number": "wricef_id",
    "wricef code": "wricef_id",

    "module": "module_name",
    "module name": "module_name",
    "sap module": "module_name",
    "sap module name": "module_name",

    "t-code": "t_code",
    "tcode": "t_code",
    "t code": "t_code",
    "transaction code": "t_code",

    "project code": "project_code",
    "project id": "project_code",
}


# ==================================================
# SETTINGS
# ==================================================

# Sirf document ke starting area ko inspect karna hai.
# Poora body metadata ke liye scan nahi karna.
HEADER_MAX_LINES = 100

# Metadata block start hone ke baad agar itni
# consecutive normal/content lines mil jayein,
# metadata section finished samjhenge.
MAX_CONTENT_LINES_AFTER_METADATA = 3


# ==================================================
# NORMALIZE FIELD NAME
# ==================================================

def normalize_key(
    key: str,
) -> str:
    """
    Converts actual document field name into
    clean metadata key.

    Examples:

    WRICEF ID
        -> wricef_id

    SAP Module Name
        -> module_name

    Object Type
        -> object_type

    Company Name
        -> company_name
    """

    cleaned_key = re.sub(
        r"\s+",
        " ",
        key.strip().lower(),
    )

    # Known alias
    if cleaned_key in ALIASES:
        return ALIASES[cleaned_key]

    # Dynamic field
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        cleaned_key,
    ).strip("_")


# ==================================================
# VALIDATE FIELD NAME
# ==================================================

def is_field_name(
    value: str,
) -> bool:
    """
    Checks whether left side looks like
    a real document field name.
    """

    value = value.strip()

    if not value:
        return False

    # Field name should be reasonably short
    if len(value) > 80:
        return False

    # Too many words usually means paragraph
    if len(value.split()) > 10:
        return False

    # Sentence endings normally indicate content
    if value.endswith(
        (
            ".",
            "?",
            "!",
        )
    ):
        return False

    # Avoid sentence-like values
    if any(
        symbol in value
        for symbol in [
            ";",
            "?",
            "!",
        ]
    ):
        return False

    return True


# ==================================================
# VALIDATE FIELD VALUE
# ==================================================

def is_field_value(
    value: str,
) -> bool:
    """
    Checks whether right side looks like
    short structured metadata instead of
    normal document paragraph.
    """

    value = value.strip()

    if not value:
        return False

    # Metadata normally short hoti hai
    if len(value) > 250:
        return False

    if len(value.split()) > 35:
        return False

    return True


# ==================================================
# PARSE ONE STRUCTURED FIELD
# ==================================================

def parse_metadata_line(
    line: str,
):
    """
    Detects structured file metadata.

    Supported:

    Company Name: ABC Ltd
    WRICEF ID: WR001
    Module = CO
    Object Type - Report
    T-Code | KO01

    Multi-column table rows are NOT treated
    as metadata.
    """

    line = line.strip()

    if not line:
        return None


    # --------------------------------------------------
    # Field: Value
    # Field = Value
    # --------------------------------------------------

    match = re.match(
        r"^([^:=]{2,80}?)\s*[:=]\s*(.+)$",
        line,
    )


    # --------------------------------------------------
    # Field - Value
    # Spaces around dash required
    # --------------------------------------------------

    if not match:

        match = re.match(
            r"^(.{2,80}?)\s+-\s+(.+)$",
            line,
        )


    # --------------------------------------------------
    # Field | Value
    #
    # ONLY exactly two useful cells.
    # Larger tables remain document content.
    # --------------------------------------------------

    if not match and "|" in line:

        cells = [
            cell.strip()
            for cell in line.split("|")
            if cell.strip()
        ]

        if len(cells) == 2:

            raw_key = cells[0]
            field_value = cells[1]

            if (
                is_field_name(raw_key)
                and is_field_value(field_value)
            ):

                key = normalize_key(
                    raw_key
                )

                if key:

                    return {
                        "key": key,
                        "raw_key": raw_key,
                        "value": field_value,
                        "original_line": line,
                    }

        return None


    if not match:
        return None


    # --------------------------------------------------
    # GET FIELD + VALUE
    # --------------------------------------------------

    raw_key = match.group(1).strip()
    field_value = match.group(2).strip()


    if not is_field_name(
        raw_key
    ):
        return None


    if not is_field_value(
        field_value
    ):
        return None


    key = normalize_key(
        raw_key
    )

    if not key:
        return None


    return {
        "key": key,
        "raw_key": raw_key,
        "value": field_value,
        "original_line": line,
    }


# ==================================================
# GET DOCUMENT START
# ==================================================

def get_starting_lines(
    documents: list[Document],
):
    """
    Reads document from the beginning in its
    original order.

    Example:

    Document Title
    Company Name: ABC
    Project Name: SAP Implementation
    WRICEF ID: WR001
    Module: CO

    Overview
    This document explains...
    """

    lines = []

    for document in documents:

        if not document.page_content:
            continue

        for line in (
            document.page_content.splitlines()
        ):

            cleaned = line.strip()

            if cleaned:

                lines.append(
                    cleaned
                )

            if len(lines) >= HEADER_MAX_LINES:
                return lines

    return lines


# ==================================================
# ANALYZE METADATA BLOCK
# ==================================================

def analyze_metadata_block(
    documents: list[Document],
):
    """
    Reads the file from the beginning.

    Logic:

    Initial standalone title/company/document-name lines
    are allowed before metadata starts.

    Once structured Field:Value metadata starts,
    fields are collected.

    When normal document content starts and continues,
    metadata extraction stops.

    Returns:

    metadata
    metadata_lines
    """

    starting_lines = get_starting_lines(
        documents
    )

    metadata = {}
    metadata_lines = set()

    metadata_started = False
    consecutive_content_lines = 0


    for line in starting_lines:

        parsed = parse_metadata_line(
            line
        )


        # ==================================================
        # STRUCTURED METADATA FIELD
        # ==================================================

        if parsed:

            metadata_started = True
            consecutive_content_lines = 0

            key = parsed[
                "key"
            ]

            value = parsed[
                "value"
            ]


            # Preserve first actual value
            if key not in metadata:

                metadata[
                    key
                ] = value


            # Remember exact line so builder can
            # separate metadata from body content
            metadata_lines.add(
                parsed[
                    "original_line"
                ]
            )

            continue


        # ==================================================
        # BEFORE METADATA STARTS
        # ==================================================
        #
        # Example:
        #
        # ABC Company
        # Technical Specification Document
        #
        # These standalone lines are not automatically
        # converted into metadata because they are not
        # Field:Value data.
        # ==================================================

        if not metadata_started:
            continue


        # ==================================================
        # METADATA HAS STARTED, NOW NORMAL CONTENT FOUND
        # ==================================================

        consecutive_content_lines += 1


        if (
            consecutive_content_lines
            >= MAX_CONTENT_LINES_AFTER_METADATA
        ):
            break


    return (
        metadata,
        metadata_lines,
    )


# ==================================================
# PUBLIC: EXTRACT FILE METADATA
# ==================================================

def extract_business_metadata(
    documents: list[Document],
) -> dict:
    """
    Returns actual structured metadata found
    near the beginning of the file.

    Example:

    Company Name: ABC
    Project Name: SAP S4
    WRICEF ID: WR001
    Module: CO
    Object Type: Report

    becomes:

    {
        "company_name": "ABC",
        "project_name": "SAP S4",
        "wricef_id": "WR001",
        "module_name": "CO",
        "object_type": "Report"
    }

    Fields are dynamic.
    """

    metadata, _ = analyze_metadata_block(
        documents
    )

    return metadata


# ==================================================
# PUBLIC: GET METADATA LINES
# ==================================================

def get_metadata_lines(
    documents: list[Document],
) -> set[str]:
    """
    Returns only the exact Field:Value lines
    recognized as metadata.

    metadata_builder.py can separate these
    structured fields from the actual document body.
    """

    _, metadata_lines = (
        analyze_metadata_block(
            documents
        )
    )

    return metadata_lines