from langchain_community.utilities import SQLDatabase
from config.settings import settings


def get_sql_database() -> SQLDatabase:
    """
    Create a LangChain SQLDatabase wrapper for SQLite.
    SQLite file lives at data/reviewiq.db — no server or credentials needed.
    """
    return SQLDatabase.from_uri(
        settings.database_url,
        include_tables=["products", "reviews"],
        sample_rows_in_table_info=3,
    )