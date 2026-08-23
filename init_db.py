from database.database import Base, engine
from database import models


def init_database():
    """
    Creates all database tables defined
    inside database/models.py.
    """

    Base.metadata.create_all(
        bind=engine
    )

    print(
        "Database tables created successfully."
    )


if __name__ == "__main__":
    init_database()