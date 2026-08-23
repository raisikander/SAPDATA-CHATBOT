import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
)


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

# Load values from .env
load_dotenv()


# --------------------------------------------------
# DATABASE URL
# --------------------------------------------------

DATABASE_URL = os.getenv(
    "DATABASE_URL"
)

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL is missing from .env"
    )


# --------------------------------------------------
# DATABASE ENGINE
# --------------------------------------------------

# pool_pre_ping=True checks dead/stale
# connections before using them.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)


# --------------------------------------------------
# DATABASE SESSION
# --------------------------------------------------

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


# --------------------------------------------------
# BASE MODEL
# --------------------------------------------------

# All SQLAlchemy models will inherit from Base.
Base = declarative_base()


# --------------------------------------------------
# DATABASE DEPENDENCY
# --------------------------------------------------

def get_db():
    """
    Creates a database session.

    Later FastAPI endpoints can use this
    function to safely open/close DB sessions.
    """

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()