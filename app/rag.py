import os
from typing import List, Optional, Tuple

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.globals import set_llm_cache
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_redis import RedisCache

from .utils import get_vector_store

SYSTEM = """You are a grounded company knowledge assistant.
Always base answers strictly on the provided context.
If the answer isn't present, reply with "I don't know."
Respond concisely and clearly.
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("user",
     "Question:\n{input}\n\n"
     "Context:\n{context}\n\n"
     "Rule: Prefer the most recent policy by effective date.")
])


def setup_cache() -> None:
    """Cache LLM answers in Redis, keyed on the exact prompt (question + context).

    A semantic cache is risky here: prompts share most of their text, and near-identical
    questions ("domestic per diem" / "international per diem") need different answers.
    The app still works without Redis, just uncached.
    """
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return
    try:
        set_llm_cache(RedisCache(redis_url=redis_url, ttl=24 * 60 * 60))
        print("CACHE: Redis enabled")
    except Exception as e:
        print(f"CACHE: disabled, Redis unavailable ({e})")


async def _build_chain(category: Optional[str] = None):
    store = await get_vector_store()

    search_kwargs = {"k": int(os.getenv("RETRIEVAL_K", "10"))}
    if category:
        search_kwargs["filter"] = {"category": category}

    retriever = ContextualCompressionRetriever(
        base_retriever=store.as_retriever(search_kwargs=search_kwargs),
        base_compressor=CohereRerank(top_n=3, model="rerank-multilingual-v3.0"),
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return create_retrieval_chain(retriever, create_stuff_documents_chain(llm, PROMPT))


async def answer_with_docs_async(
    question: str, category: Optional[str] = None
) -> Tuple[str, List[str], List[str]]:
    """Return the answer, the source files, and the text chunks it was based on."""
    chain = await _build_chain(category)
    result = await chain.ainvoke({"input": question})

    docs: List[Document] = result["context"]
    sources = sorted({d.metadata["source"] for d in docs if d.metadata.get("source")})
    return result["answer"], sources, [d.page_content for d in docs]
