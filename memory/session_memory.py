from sqlalchemy.orm import Session

from database.database import SessionLocal
from database.models import (
    ChatSession,
    ChatMessage,
)


# --------------------------------------------------
# CREATE NEW CHAT SESSION
# --------------------------------------------------

def create_session(
    selected_module: str,
) -> str:
    """
    Creates a new isolated chat session
    for the selected SAP module.

    Returns:
        session_id
    """

    db = SessionLocal()

    try:
        # Normalize module
        selected_module = (
            selected_module
            .strip()
            .upper()
        )

        new_session = ChatSession(
            selected_module=selected_module
        )

        db.add(
            new_session
        )

        db.commit()

        db.refresh(
            new_session
        )

        return new_session.session_id

    finally:
        db.close()


# --------------------------------------------------
# GET SESSION
# --------------------------------------------------

def get_session(
    session_id: str,
):
    """
    Gets one specific session.

    Returns None if session does not exist.
    """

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

        return {
            "session_id":
                session.session_id,

            "selected_module":
                session.selected_module,

            "created_at":
                session.created_at,
        }

    finally:
        db.close()


# --------------------------------------------------
# SAVE MESSAGE
# --------------------------------------------------

def save_message(
    session_id: str,
    role: str,
    message: str,
):
    """
    Saves one user or assistant message
    inside one specific session.
    """

    role = role.strip().lower()

    if role not in {
        "user",
        "assistant",
    }:
        raise ValueError(
            "Role must be 'user' or 'assistant'."
        )

    db = SessionLocal()

    try:
        # Make sure session exists
        session_exists = (
            db.query(ChatSession)
            .filter(
                ChatSession.session_id
                == session_id
            )
            .first()
        )

        if session_exists is None:
            raise ValueError(
                "Session does not exist."
            )

        new_message = ChatMessage(
            session_id=session_id,
            role=role,
            message=message.strip(),
        )

        db.add(
            new_message
        )

        db.commit()

    finally:
        db.close()


# --------------------------------------------------
# GET CHAT HISTORY
# --------------------------------------------------

def get_chat_history(
    session_id: str,
    limit: int = 20,
):
    """
    Returns chat history ONLY for the
    requested session.

    Session A cannot receive Session B history.
    """

    db = SessionLocal()

    try:
        messages = (
            db.query(ChatMessage)
            .filter(
                ChatMessage.session_id
                == session_id
            )
            .order_by(
                ChatMessage.created_at.desc(),
                ChatMessage.id.desc(),
            )
            .limit(limit)
            .all()
        )

        # Query latest messages leti hai.
        # LLM ko chronological order chahiye.
        messages.reverse()

        return [
            {
                "role": message.role,
                "message": message.message,
                "created_at": message.created_at,
            }
            for message in messages
        ]

    finally:
        db.close()


# --------------------------------------------------
# FORMAT HISTORY FOR RAG
# --------------------------------------------------

def format_chat_history(
    session_id: str,
    limit: int = 20,
) -> str:
    """
    Converts session history into readable
    context for the RAG prompt.
    """

    history = get_chat_history(
        session_id=session_id,
        limit=limit,
    )

    if not history:
        return "No previous conversation."

    lines = []

    for item in history:

        role = item[
            "role"
        ].capitalize()

        message = item[
            "message"
        ]

        lines.append(
            f"{role}: {message}"
        )

    return "\n".join(
        lines
    )