from drive.folder_manager import list_main_folders
from memory.session_memory import create_session
from rag.rag_chain import generate_rag_answer


def select_module():
    """
    Shows available SAP modules and
    lets the user select one.
    """

    folders = list_main_folders()

    if not folders:
        raise ValueError(
            "No SAP modules found."
        )

    print(
        "\n========== AVAILABLE SAP MODULES =========="
    )

    for index, folder in enumerate(
        folders,
        start=1,
    ):
        print(
            f"{index}. {folder['name']}"
        )

    print(
        "===========================================\n"
    )

    while True:

        choice = input(
            "Select Module Number: "
        ).strip()

        try:
            selected_index = int(choice) - 1

            if 0 <= selected_index < len(folders):
                return folders[selected_index]

        except ValueError:
            pass

        print(
            "Invalid selection. Try again."
        )


def run_backend_test():
    """
    Tests the existing ChromaDB + RAG pipeline.

    This file DOES NOT:
    - reload documents
    - create chunks
    - create embeddings
    - store documents again
    """

    # ----------------------------------------------
    # SELECT MODULE
    # ----------------------------------------------

    selected_folder = select_module()

    folder_name = selected_folder[
        "name"
    ]

    print(
        "\nSelected Module:",
        folder_name,
    )

    # ----------------------------------------------
    # CREATE SESSION
    # ----------------------------------------------

    session_id = create_session(
        selected_module=folder_name
    )

    print(
        "Session Created:",
        session_id,
    )

    print(
        "\nExisting ChromaDB will be used."
    )

    print(
        "Type 'exit' to stop.\n"
    )

    # ----------------------------------------------
    # CHAT LOOP
    # ----------------------------------------------

    while True:

        question = input(
            "You: "
        ).strip()

        if not question:
            continue

        if question.lower() == "exit":

            print(
                "\nBackend testing ended."
            )

            break

        try:

            result = generate_rag_answer(
                question=question,
                session_id=session_id,
            )

        except Exception as error:

            print(
                "\nERROR:",
                type(error).__name__,
                "|",
                str(error),
            )

            continue

        # ------------------------------------------
        # ANSWER
        # ------------------------------------------

        print(
            "\nAssistant:"
        )

        print(
            result.get(
                "answer",
                "No answer returned.",
            )
        )

        # ------------------------------------------
        # SOURCES
        # ------------------------------------------

        sources = result.get(
            "sources",
            [],
        )

        if sources:

            print(
                "\nSources:"
            )

            for source in sources:

                print(
                    "-",
                    source.get(
                        "file_name",
                        "Unknown File",
                    ),
                )

        print(
            "\nQuery Type:",
            result.get(
                "query_type",
                "unknown",
            )
        )

        print(
            "-" * 60
        )


if __name__ == "__main__":
    run_backend_test()