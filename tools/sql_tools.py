from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings

# Schema is pre-injected in the system prompt, so only query execution tools are needed.
_QUERY_TOOLS = {"sql_db_query", "sql_db_query_checker"}


def get_sql_llm() -> ChatNVIDIA:
    return ChatNVIDIA(
        model=settings.QWEN_MODEL,
        temperature=0,
        api_key=settings.QWEN_API_KEY,
    )


def get_sql_tools(db: SQLDatabase, llm: ChatNVIDIA) -> list:
    all_tools = SQLDatabaseToolkit(db=db, llm=llm).get_tools()
    return [t for t in all_tools if t.name in _QUERY_TOOLS]
