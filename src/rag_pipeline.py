import logging 
from typing import Dict,List
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm_client import get_chat_model
from src.chunking import build_parent_lookup
from src.indexing import load_doc_store,load_vector_store
from src.memory import format_history,get_recent_messages
from src.refinement import describe_source, refine_content
from src.reranking import rerank_documents
from src.retrieval import (build_keyword_retriever, generate_query_variants, hybrid_retrieve, recover_parents)

logger = logging.getLogger("__name__")


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a document-based question answering assistant.

Answer the question using ONLY the information in the provided context.

Rules:
- Do not use your general knowledge.
- Do not guess or make assumptions.
- If the answer is not present in the context, respond exactly:
  I couldn't find this information in the uploaded documents.
- Cite supporting sources using their source numbers, such as [1].
- Never invent citations.

Context:
{context}
"""
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)



#Load everything required for retrieval
def load_pipeline() ->Dict[str,object] :
    parents,children = load_doc_store()
    if not children:
        raise FileNotFoundError(
            "No indexed document found. Build the vector DB first."
        )

    return {
        "vector_store" : load_vector_store(),  #for semantic search
        "keyword_retriever" : build_keyword_retriever(children),  #for BM25 Keyword search
        "parent_lookup" : build_parent_lookup(parents)   #Helps retrieve original parent chunks using child chunks.
    }


def answer_question(
    question: str,
    pipeline: Dict[str, object],
    memory: InMemoryChatMessageHistory
) -> Dict[str, object]:

    if not question or not question.strip():
        raise ValueError("Please type question first.")

    # 1. Get conversation history
    history_text = format_history(memory)

    # 2. Generate alternative search queries
    queries = generate_query_variants(question, history_text)

    # 3. Retrieve relevant child chunks using hybrid search
    candidate_children = hybrid_retrieve(
        queries,
        pipeline["vector_store"],
        pipeline["keyword_retriever"]
    )

    if not candidate_children:
        return {
            "answer": "I couldn't find this information in the uploaded documents.",
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": [],
                "reranked": [],
                "final_context": [],
            },
        }

    # 4. Recover corresponding parent documents
    candidate_parents = recover_parents(
        pipeline["parent_lookup"],
        candidate_children
    )

    if not candidate_parents:
        return {
            "answer": "I couldn't find this information in the uploaded documents.",
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": summarise_documents(candidate_children),
                "reranked": [],
                "final_context": [],
            },
        }

    # 5. Rerank documents by relevance
    reranked = rerank_documents(question, candidate_parents)

    # 6. Remove irrelevant chunks and apply context budget
    selected, context_text = refine_content(reranked)

    # 7. If no relevant context remains, do not call the LLM
    if not selected:
        return {
            "answer": "I couldn't find this information in the uploaded documents.",
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": summarise_documents(candidate_children),
                "reranked": summarise_documents(reranked),
                "final_context": [],
            },
        }

    # 8. Generate answer using the selected document context
    answer = generate_answer(
        question,
        context_text,
        memory
    )

    # 9. Collect sources
    sources = list(dict.fromkeys(    #removes duplicate source entries while preserving their order.
    describe_source(document)
    for document in selected
))

    # 10. Return answer, sources and debugging information
    return {
        "answer": answer,
        "sources": sources,
        "debug": {
            "original_query": question,
            "generated_queries": queries,
            "retrieved": summarise_documents(candidate_children),
            "reranked": summarise_documents(reranked),
            "final_context": summarise_documents(selected),
        },
    }

#Sends the final question and retrieved context to the LLM.

def generate_answer(
    question: str,
    context_text: str,
    memory: InMemoryChatMessageHistory
) -> str:

    chain = ANSWER_PROMPT | get_chat_model() | StrOutputParser()

    try:
        return chain.invoke(
            {
                "question": question,
                "context": context_text,
                "history": get_recent_messages(memory),
            }
        )

    except Exception as err:
        logger.exception("Answer generation failed")
        return "Answer generation failed."


#Creates a short summary of retrieved documents for debugging.
def summarise_documents(documents: List[Document], preview_chars : int =300) -> List[dict]:
    summaries = []
    for document in documents:
        score = document.metadata.get("rerank_score")
        summaries.append(
            {
                "source" : describe_source(document),
                "score" : round(score, 3) if score is not None else None,
                "preview" : document.page_content[:preview_chars].strip(),
            }
        )

    return summaries