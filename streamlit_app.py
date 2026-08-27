import re
import traceback

import streamlit as st

from database.database import SessionLocal
from database.models import ChatSession
from drive.folder_manager import list_main_folders
from memory.session_memory import (
    create_session,
    get_chat_history,
)
from rag.rag_chain import generate_rag_answer


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="SAP Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# UI STYLE
# ==================================================

st.markdown(
    """
<style>

/* ==================================================
   GLOBAL
   ================================================== */

html {
    scroll-behavior: smooth;
}

.stApp {
    background: #f6f8fc;
    color: #0f172a;
}

.block-container {
    max-width: 1150px;
    padding-top: 1.5rem;
    padding-bottom: 7rem;
}


/* ==================================================
   MAIN PAGE SCROLLBAR
   ================================================== */

[data-testid="stAppViewContainer"] {
    overflow-y: auto !important;
}

[data-testid="stAppViewContainer"]::-webkit-scrollbar {
    width: 10px;
}

[data-testid="stAppViewContainer"]::-webkit-scrollbar-track {
    background: #f1f5f9;
}

[data-testid="stAppViewContainer"]::-webkit-scrollbar-thumb {
    background: #94a3b8;
    border-radius: 10px;
}

[data-testid="stAppViewContainer"]::-webkit-scrollbar-thumb:hover {
    background: #64748b;
}


/* ==================================================
   SIDEBAR
   ================================================== */

section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #f8fafc !important;
}


/* ==================================================
   SIDEBAR SCROLLBAR
   ================================================== */

section[data-testid="stSidebar"] > div {
    overflow-y: auto !important;
}

section[data-testid="stSidebar"] > div::-webkit-scrollbar {
    width: 6px;
}

section[data-testid="stSidebar"] > div::-webkit-scrollbar-track {
    background: #0f172a;
}

section[data-testid="stSidebar"] > div::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 10px;
}

section[data-testid="stSidebar"] > div::-webkit-scrollbar-thumb:hover {
    background: #64748b;
}


/* ==================================================
   SIDEBAR BUTTONS
   ================================================== */

section[data-testid="stSidebar"] .stButton button {
    width: 100%;
    min-height: 44px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #1e293b;
    color: white !important;
    transition: 0.2s ease;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #334155;
    border-color: #64748b;
}

section[data-testid="stSidebar"] .stButton button p {
    color: white !important;
}


/* ==================================================
   MODULE SELECT
   ================================================== */

section[data-testid="stSidebar"]
div[data-baseweb="select"] > div {
    background: white !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"]
div[data-baseweb="select"] span {
    color: #0f172a !important;
}


/* ==================================================
   MAIN CONTAINER
   ================================================== */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 16px;
}


/* ==================================================
   CHAT MESSAGES
   ================================================== */

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    margin-bottom: 12px;
    box-shadow:
        0 3px 12px
        rgba(15, 23, 42, 0.04);
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong {
    color: #0f172a !important;
    line-height: 1.65;
}


/* ==================================================
   CHAT INPUT - CLEAN MODERN
   ================================================== */

[data-testid="stChatInput"] {
    background: white !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 18px !important;
    box-shadow:
        0 8px 28px
        rgba(15, 23, 42, 0.10);
    padding: 4px !important;
    transition: all 0.2s ease;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #3b82f6 !important;
    box-shadow:
        0 0 0 3px rgba(59, 130, 246, 0.12),
        0 8px 28px rgba(15, 23, 42, 0.10);
}

[data-testid="stChatInput"] textarea {
    background: white !important;
    color: #0f172a !important;
    caret-color: #2563eb !important;
    font-size: 15px !important;
    line-height: 1.5 !important;
    padding: 12px 14px !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] button {
    background: #2563eb !important;
    border-radius: 12px !important;
    margin-right: 6px !important;
    transition: 0.2s ease;
}

[data-testid="stChatInput"] button:hover {
    background: #1d4ed8 !important;
    transform: translateY(-1px);
}


/* ==================================================
   FIELD / METRIC CARDS
   ================================================== */

[data-testid="stMetric"] {
    background: #f8fafc;
    border:
        1px solid #e2e8f0;
    padding: 14px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #64748b;
}

[data-testid="stMetricValue"] {
    color: #0f172a;
    font-size: 18px;
}


/* ==================================================
   TABLES
   ================================================== */

[data-testid="stChatMessage"] table {
    width: 100%;
    border-collapse: collapse;
}

[data-testid="stChatMessage"] th {
    background: #f1f5f9;
    color: #0f172a !important;
    padding: 9px;
}

[data-testid="stChatMessage"] td {
    color: #0f172a !important;
    padding: 9px;
}


/* ==================================================
   DIVIDERS
   ================================================== */

hr {
    border-color: #e2e8f0;
}


/* ==================================================
   FINAL UI POLISH
   ================================================== */

.block-container {
    max-width: 1180px;
    padding-top: 1.15rem;
}

.sap-module-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 76px;
    padding: 10px 16px;
    border-radius: 12px;
    background: #dbeafe;
    border: 1px solid #bfdbfe;
    color: #2563eb;
    font-weight: 700;
    font-size: 0.95rem;
}

[data-testid="stMetric"] {
    min-height: 92px;
}

section[data-testid="stSidebar"] .stButton button {
    text-align: left;
}

</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# SESSION STATE
# ==================================================

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None

if "active_module" not in st.session_state:
    st.session_state.active_module = None

if "module_selector" not in st.session_state:
    st.session_state.module_selector = None

if "pending_module_selector" not in st.session_state:
    st.session_state.pending_module_selector = None


# ==================================================
# AVAILABLE MODULES
# ==================================================

@st.cache_data(ttl=300)
def get_available_modules():

    try:
        folders = list_main_folders()

        modules = [
            folder["name"]
            for folder in folders
        ]

        if modules:
            return modules

    except Exception:
        pass

    return [
        "CO",
        "FI",
        "MM",
        "PP",
        "QM",
        "SD",
        "WM",
    ]


# ==================================================
# DATABASE HELPERS
# ==================================================

def get_all_sessions():

    db = SessionLocal()

    try:
        sessions = (
            db.query(ChatSession)
            .order_by(
                ChatSession.created_at.desc()
            )
            .all()
        )

        return [
            {
                "session_id":
                    session.session_id,

                "selected_module":
                    session.selected_module,
            }

            for session in sessions
        ]

    finally:
        db.close()


def get_session_module(
    session_id: str,
):

    db = SessionLocal()

    try:
        session = (
            db.query(ChatSession)
            .filter(
                ChatSession.session_id
                == session_id
            )
            .first()
        )

        if session is None:
            return None

        return session.selected_module

    finally:
        db.close()


# ==================================================
# SESSION TITLE
# ==================================================

def get_session_title(
    session_id: str,
    module_name: str,
):

    """Prefer a meaningful user question over a trivial greeting."""

    history = get_chat_history(
        session_id=session_id,
        limit=20,
    )

    trivial_messages = {
        "hi",
        "hello",
        "hey",
        "salam",
        "aoa",
        "assalamualaikum",
        "thanks",
        "thank you",
    }

    fallback_text = None

    for item in history:

        if item["role"] != "user":
            continue

        title_text = item["message"].strip()

        if not title_text:
            continue

        if fallback_text is None:
            fallback_text = title_text

        if title_text.lower() in trivial_messages:
            continue

        if len(title_text) > 28:
            title_text = title_text[:28] + "..."

        return f"{module_name} • {title_text}"

    if fallback_text:

        if len(fallback_text) > 28:
            fallback_text = fallback_text[:28] + "..."

        return f"{module_name} • {fallback_text}"

    return f"{module_name} • New Chat"


# ==================================================
# CREATE SESSION
# ==================================================

def start_new_session(
    module_name: str,
):

    session_id = create_session(
        selected_module=module_name
    )

    st.session_state.active_session_id = (
        session_id
    )

    st.session_state.active_module = (
        module_name
    )


# ==================================================
# LOAD SESSION
# ==================================================

def load_existing_session(
    session_id: str,
):

    """
    Loads an existing isolated chat session.
    """

    module_name = get_session_module(
        session_id
    )

    if module_name is None:
        return

    st.session_state.active_session_id = (
        session_id
    )

    st.session_state.active_module = (
        module_name
    )

    st.session_state.pending_module_selector = (
        module_name
    )


# ==================================================
# EXTRACT ANSWER FIELDS
# ==================================================

def extract_answer_fields(
    answer: str,
):

    fields = []
    body_lines = []

    for line in answer.splitlines():

        stripped = line.strip()

        # ------------------------------------------
        # Markdown:
        # **WRICEF ID:** ABC
        # ------------------------------------------

        match = re.match(
            r"^\*\*([^\*:\n]{1,60}):\*\*\s*(.+)$",
            stripped,
        )

        # ------------------------------------------
        # Plain:
        # WRICEF ID: ABC
        # ------------------------------------------

        if not match:

            match = re.match(
                r"^([^:\n]{2,50}):\s+(.{1,300})$",
                stripped,
            )

        if match:

            label = (
                match.group(1)
                .strip()
            )

            value = (
                match.group(2)
                .strip()
            )

            normalized_label = (
                label
                .strip()
                .lower()
            )

            hidden_ui_fields = {
                "section",
                "section heading",
                "heading",
                "section number",
                "section level",
                "section path",
                "parent section",
            }

            if normalized_label in hidden_ui_fields:

                body_lines.append(line)

                continue

            if (
                len(label.split()) <= 7
                and len(value) <= 300
            ):

                fields.append(
                    (
                        label,
                        value,
                    )
                )

                continue

        body_lines.append(line)

    body = (
        "\n".join(
            body_lines
        )
        .strip()
    )

    return (
        fields,
        body,
    )


# ==================================================
# FIELD CARDS
# ==================================================

def render_field_cards(
    fields,
):

    if not fields:
        return

    st.caption(
        "DOCUMENT INFORMATION"
    )

    # ----------------------------------------------
    # 3 CARDS PER ROW
    # ----------------------------------------------

    for start in range(
        0,
        len(fields),
        3,
    ):

        row = fields[
            start:start + 3
        ]

        columns = st.columns(
            len(row)
        )

        for column, (
            label,
            value,
        ) in zip(
            columns,
            row,
        ):

            with column:

                st.metric(
                    label=label,
                    value=value,
                )


# ==================================================
# RENDER ASSISTANT ANSWER
# ==================================================

def render_assistant_answer(
    answer: str,
):

    if not answer:
        return

    fields, body = (
        extract_answer_fields(
            answer
        )
    )

    if fields:

        render_field_cards(
            fields
        )

    if body:

        st.markdown(
            body
        )


# ==================================================
# RENDER SOURCES
# ==================================================

def render_sources(sources):

    """Display source files returned by the existing RAG backend."""

    if not sources:
        return

    cleaned_sources = []

    seen = set()

    for source in sources:

        file_name = (
            source.get("file_name")
            or "Unknown File"
        )

        subfolder_path = (
            source.get("subfolder_path")
            or ""
        )

        key = (
            file_name,
            subfolder_path
        )

        if key in seen:
            continue

        seen.add(key)

        cleaned_sources.append(
            (
                file_name,
                subfolder_path
            )
        )

    if not cleaned_sources:
        return

    with st.expander(
        f"Sources ({len(cleaned_sources)})",
        expanded=False,
    ):

        for file_name, subfolder_path in cleaned_sources:

            st.markdown(
                f"📄 `{file_name}`"
            )

            if subfolder_path:

                st.caption(
                    subfolder_path
                )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    # ----------------------------------------------
    # BRAND
    # ----------------------------------------------

    st.title(
        "📘 SAP Assistant"
    )

    st.caption(
        "Enterprise Document Intelligence"
    )

    st.divider()


    # ----------------------------------------------
    # MODULE SELECT
    # ----------------------------------------------

    modules = (
        get_available_modules()
    )

    # Restore the module of an opened historical session
    # BEFORE the selectbox widget is instantiated.

    pending_module = (
        st.session_state.pending_module_selector
    )

    if (
        pending_module
        and pending_module in modules
    ):

        st.session_state.module_selector = (
            pending_module
        )

        st.session_state.pending_module_selector = None

    if (
        st.session_state.module_selector
        not in modules
    ):

        st.session_state.module_selector = (
            modules[0]
        )

    module_selector_value = st.selectbox(
        "Select Module",
        modules,
        key="module_selector",
    )

    if (
        st.session_state.active_session_id
        is None
    ):

        st.session_state.active_module = (
            module_selector_value
        )


    # ----------------------------------------------
    # NEW CONVERSATION
    # ----------------------------------------------

    if st.button(
        "＋ New Conversation",
        use_container_width=True,
        type="primary",
    ):

        start_new_session(
            module_selector_value
        )

        st.rerun()


    st.divider()


    # ----------------------------------------------
    # RECENT CHATS
    # ----------------------------------------------

    st.subheader(
        "Recent Chats"
    )

    sessions = (
        get_all_sessions()
    )

    if not sessions:

        st.caption(
            "No conversations yet."
        )

    for session in sessions:

        current_session_id = (
            session["session_id"]
        )

        module_name = (
            session["selected_module"]
        )

        title = get_session_title(
            session_id=
                current_session_id,

            module_name=
                module_name,
        )

        if (
            current_session_id
            == st.session_state.active_session_id
        ):

            title = (
                "● "
                + title
            )

        if st.button(
            title,
            key=
                f"session_{current_session_id}",
            use_container_width=True,
        ):

            load_existing_session(
                current_session_id
            )

            st.rerun()


# ==================================================
# MAIN HEADER
# ==================================================

active_module = (
    st.session_state.active_module
    or "Not Selected"
)


with st.container(
    border=True
):

    left, right = st.columns(
        [
            5,
            1,
        ],
        vertical_alignment="center",
    )

    with left:

        st.title(
            "📘 SAP Document Assistant"
        )

        st.caption(
            "Search, understand and explore "
            "your SAP project documents."
        )

    with right:

        st.caption(
            "ACTIVE MODULE"
        )

        st.markdown(
            (
                '<div class="sap-module-badge">'
                f'{active_module}'
                '</div>'
            ),
            unsafe_allow_html=True,
        )


# ==================================================
# NO ACTIVE SESSION
# ==================================================

if (
    st.session_state.active_session_id
    is None
):

    st.write("")

    with st.container(
        border=True
    ):

        st.subheader(
            "👋 Start a new conversation"
        )

        st.write(
            "Select an SAP module from the sidebar "
            "and click **New Conversation**."
        )

        st.divider()

        st.markdown(
            """
You can ask naturally about:

- 📄 File names and file counts
- 🏢 Company and project information
- 🔖 WRICEF IDs and document fields
- 📊 Tables and structured information
- 🔄 Business processes and workflows
- 🛠️ Technical details
- 👥 Functional information
- 💬 Previous questions in this conversation
"""
        )

    st.stop()


# ==================================================
# ACTIVE SESSION
# ==================================================

session_id = (
    st.session_state.active_session_id
)


# ==================================================
# CURRENT SESSION HISTORY
# ==================================================

history = get_chat_history(
    session_id=session_id,
    limit=100,
)


# ==================================================
# DISPLAY CHAT HISTORY
# ==================================================

for item in history:

    role = item[
        "role"
    ]

    message = item[
        "message"
    ]

    if role == "user":

        with st.chat_message(
            "user",
            avatar="👤",
        ):

            st.markdown(
                message
            )

    elif role == "assistant":

        with st.chat_message(
            "assistant",
            avatar="📘",
        ):

            render_assistant_answer(
                message
            )


# ==================================================
# CHAT INPUT
# ==================================================

question = st.chat_input(
    "Ask anything about your SAP documents..."
)


# ==================================================
# PROCESS QUESTION
# ==================================================

if question:

    # ----------------------------------------------
    # USER MESSAGE
    # ----------------------------------------------

    with st.chat_message(
        "user",
        avatar="👤",
    ):

        st.markdown(
            question
        )


    # ----------------------------------------------
    # UNIFIED BACKEND ROUTING
    # ----------------------------------------------

    # rag_chain.py is the single source of truth for:
    # - greetings
    # - conversation memory
    # - document questions
    # - out-of-scope requests

    with st.chat_message(
        "assistant",
        avatar="📘",
    ):

        with st.spinner(
            "Searching relevant documents..."
        ):

            try:

                result = (
                    generate_rag_answer(
                        question=question,
                        session_id=session_id,
                    )
                )

                answer = (
                    result.get(
                        "answer"
                    )
                    or
                    "No relevant answer was found."
                )

                render_assistant_answer(
                    answer
                )

                query_type = result.get(
                    "query_type",
                    ""
                )

                if query_type == "document":

                    render_sources(
                        result.get(
                            "sources",
                            [],
                        )
                    )

            except Exception:

                print(
                    "\n========== STREAMLIT BACKEND ERROR =========="
                )

                traceback.print_exc()

                print(
                    "=============================================\n"
                )

                st.warning(
                    "I couldn't process that request. "
                    "Please try again."
                )