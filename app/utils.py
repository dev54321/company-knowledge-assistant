import os

from langchain_openai import OpenAIEmbeddings
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.engine import PGEngine
from sqlalchemy.ext.asyncio import create_async_engine

TABLE_NAME = "langchain_pg_embedding"

ENGINE = create_async_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
PG_ENGINE = PGEngine.from_engine(ENGINE)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


async def get_vector_store() -> AsyncPGVectorStore:
    return await AsyncPGVectorStore.create(
        engine=PG_ENGINE,
        embedding_service=embeddings,
        table_name=TABLE_NAME,
        metadata_json_column="langchain_metadata",
        metadata_columns=["category"],
    )
