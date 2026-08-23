from pathlib import Path

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
    UnstructuredPowerPointLoader,
    CSVLoader,
    TextLoader,
    OutlookMessageLoader,
)

from openpyxl import load_workbook


# --------------------------------------------------
# SUPPORTED FILE TYPES
# --------------------------------------------------

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".xls",
    ".pptx",
    ".csv",
    ".txt",
    ".ini",
    ".msg",
}


# --------------------------------------------------
# FILE SIGNATURE DETECTION
# --------------------------------------------------

def detect_file_signature(file_path: str) -> str:
    """
    Reads the first bytes of a file and tries
    to identify its real file format.

    Useful when a file has .xlsx extension
    but is not actually a valid XLSX file.
    """

    path = Path(file_path)

    with open(path, "rb") as file:
        header = file.read(32)

    # Modern Office formats such as XLSX/DOCX/PPTX
    # are internally ZIP files and normally start with PK.
    if header.startswith(b"PK"):
        return "ZIP_BASED_OFFICE"

    # Old Microsoft Office binary format.
    # Typical .xls files use OLE Compound File format.
    if header.startswith(
        bytes.fromhex("D0CF11E0A1B11AE1")
    ):
        return "OLD_EXCEL_XLS"

    # HTML exported as Excel
    lowered = header.lower()

    if (
        b"<html" in lowered
        or b"<!doctype" in lowered
    ):
        return "HTML"

    # XML-based content
    if (
        lowered.startswith(b"<?xml")
        or b"<workbook" in lowered
    ):
        return "XML"

    # Try to detect plain text / CSV-like data
    try:

        sample = path.read_bytes()[:2048]

        decoded = sample.decode(
            "utf-8"
        )

        if "," in decoded:
            return "CSV_OR_TEXT"

        if decoded.strip():
            return "TEXT"

    except UnicodeDecodeError:
        pass

    return "UNKNOWN"


# --------------------------------------------------
# OPENPYXL FALLBACK
# --------------------------------------------------

def load_xlsx_with_openpyxl(
    file_path: str,
):
    """
    Reads XLSX workbook using openpyxl.

    Used only when LangChain
    UnstructuredExcelLoader fails.
    """

    workbook = load_workbook(
        filename=file_path,
        data_only=True,
        read_only=True,
    )

    text_parts = []

    # Read every worksheet
    for sheet in workbook.worksheets:

        text_parts.append(
            f"Sheet: {sheet.title}"
        )

        # Read every row
        for row in sheet.iter_rows(
            values_only=True
        ):

            values = [
                str(value).strip()
                for value in row
                if value is not None
                and str(value).strip()
            ]

            if values:

                text_parts.append(
                    " | ".join(values)
                )

    workbook.close()

    content = "\n".join(
        text_parts
    )

    if not content.strip():
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path,
                "excel_loader":
                    "openpyxl_fallback",
            },
        )
    ]


# --------------------------------------------------
# TEXT FALLBACK
# --------------------------------------------------

def load_text_fallback(
    file_path: str,
):
    """
    Tries to read a wrongly named Excel file
    as plain text.

    Useful when extension is .xlsx but actual
    file contains text/CSV-like content.
    """

    loader = TextLoader(
        file_path,
        encoding="utf-8",
        autodetect_encoding=True,
    )

    return loader.load()


# --------------------------------------------------
# CENTRAL LANGCHAIN DOCUMENT LOADER
# --------------------------------------------------

def load_document(
    file_path: str,
):
    """
    Loads one file using an appropriate
    LangChain document loader.

    XLSX strategy:

    1. LangChain UnstructuredExcelLoader
    2. openpyxl fallback
    3. File signature detection
    4. Text fallback when appropriate
    """

    path = Path(file_path)

    extension = (
        path.suffix.lower()
    )


    # --------------------------------------------------
    # PDF
    # --------------------------------------------------

    if extension == ".pdf":

        loader = PyPDFLoader(
            str(path)
        )

        return loader.load()


    # --------------------------------------------------
    # DOCX
    # --------------------------------------------------

    elif extension == ".docx":

        loader = Docx2txtLoader(
            str(path)
        )

        return loader.load()


    # --------------------------------------------------
    # XLSX
    # --------------------------------------------------

    elif extension == ".xlsx":

        # ------------------------------------------
        # TRY 1:
        # LANGCHAIN EXCEL LOADER
        # ------------------------------------------

        try:

            loader = (
                UnstructuredExcelLoader(
                    str(path)
                )
            )

            documents = (
                loader.load()
            )

            if documents:
                return documents

        except Exception as first_error:

            print(
                "XLSX primary loader failed |",
                type(first_error).__name__,
                "| Trying openpyxl fallback..."
            )


        # ------------------------------------------
        # TRY 2:
        # OPENPYXL
        # ------------------------------------------

        try:

            documents = (
                load_xlsx_with_openpyxl(
                    str(path)
                )
            )

            if documents:

                print(
                    "XLSX loaded using "
                    "openpyxl fallback."
                )

                return documents

        except Exception as fallback_error:

            print(
                "openpyxl fallback failed |",
                type(fallback_error).__name__,
                "| Detecting actual file type..."
            )


        # ------------------------------------------
        # TRY 3:
        # DETECT ACTUAL FILE FORMAT
        # ------------------------------------------

        detected_type = (
            detect_file_signature(
                str(path)
            )
        )

        print(
            "Detected File Signature:",
            detected_type
        )


        # ------------------------------------------
        # OLD XLS FILE WITH WRONG .XLSX EXTENSION
        # ------------------------------------------

        if detected_type == "OLD_EXCEL_XLS":

            raise RuntimeError(
                "File has .xlsx extension but "
                "appears to be old .xls binary format."
            )


        # ------------------------------------------
        # TEXT / CSV / HTML-LIKE FILE
        # ------------------------------------------

        elif detected_type in {
            "TEXT",
            "CSV_OR_TEXT",
            "HTML",
            "XML",
        }:

            try:

                documents = (
                    load_text_fallback(
                        str(path)
                    )
                )

                if documents:

                    for document in documents:

                        document.metadata[
                            "excel_loader"
                        ] = (
                            "text_fallback"
                        )

                        document.metadata[
                            "detected_type"
                        ] = detected_type

                    print(
                        "File loaded using "
                        "text fallback."
                    )

                    return documents

            except Exception as text_error:

                raise RuntimeError(
                    "File looks like text/HTML/XML "
                    "but text fallback also failed. "
                    f"Error: {text_error}"
                ) from text_error


        # ------------------------------------------
        # UNKNOWN FORMAT
        # ------------------------------------------

        raise RuntimeError(
            "File has .xlsx extension but "
            f"actual format is {detected_type}. "
            "Unable to safely load this file."
        )


    # --------------------------------------------------
    # OLD XLS
    # --------------------------------------------------

    elif extension == ".xls":

        loader = (
            UnstructuredExcelLoader(
                str(path)
            )
        )

        return loader.load()


    # --------------------------------------------------
    # POWERPOINT
    # --------------------------------------------------

    elif extension == ".pptx":

        loader = (
            UnstructuredPowerPointLoader(
                str(path)
            )
        )

        return loader.load()


    # --------------------------------------------------
    # CSV
    # --------------------------------------------------

    elif extension == ".csv":

        loader = CSVLoader(
            str(path)
        )

        return loader.load()


    # --------------------------------------------------
    # TXT / INI
    # --------------------------------------------------

    elif extension in {
        ".txt",
        ".ini",
    }:

        loader = TextLoader(
            str(path),
            encoding="utf-8",
            autodetect_encoding=True,
        )

        return loader.load()


    # --------------------------------------------------
    # OUTLOOK MSG
    # --------------------------------------------------

    elif extension == ".msg":

        loader = (
            OutlookMessageLoader(
                str(path)
            )
        )

        return loader.load()


    # --------------------------------------------------
    # UNSUPPORTED
    # --------------------------------------------------

    else:

        raise ValueError(
            f"Unsupported file type: {extension}"
        )