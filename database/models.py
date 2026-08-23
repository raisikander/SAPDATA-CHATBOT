import uuid

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.sql import func

from database.database import Base


# --------------------------------------------------
# CHAT SESSION MODEL
# --------------------------------------------------

class ChatSession(Base):
    """
    Stores one chatbot session.

    Each session keeps its own selected SAP module.
    """

    __tablename__ = "sessions"

    # Unique session identifier
    session_id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # Selected SAP folder/module for this session
    selected_module = Column(
        String(100),
        nullable=False,
    )

    # Session creation time
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


# --------------------------------------------------
# CHAT MESSAGE MODEL
# --------------------------------------------------

class ChatMessage(Base):
    """
    Stores user and assistant messages separately.

    Messages are isolated using session_id.
    """

    __tablename__ = "chat_messages"

    # Internal message ID
    id = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    # Links message to one specific session
    session_id = Column(
        String(36),
        ForeignKey(
            "sessions.session_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    # user / assistant
    role = Column(
        String(20),
        nullable=False,
    )

    # Actual message text
    message = Column(
        Text,
        nullable=False,
    )

    # Message creation time
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )