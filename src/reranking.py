import re
import logging
from collections import Counter
from functools import lru_cache
from typing import List,Dict
from langchain_core.documents import Document
import config

logger = logging.getLogger(__name__)


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "this", "to", "was", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}

def rerank_documents(query:str, documents : List[Document], top_k : int|None=None) -> List[Document]:
    global cross_encoder_works, fallback_reason

    if not documents:
        return []

    keep = top_k or config.RERANK_TOP_K

    if config.RERANKER_TYPE == "simple":
        return keyword_rerank(query, documents, keep)

   

def keyword_rerank(query:str, documents: List[Document], keep: int) -> List[Document]:
    for document in documents:
       document.metadata["rerank_score"] = keyword_score(query,document.page_content)

    return sort_by_score(documents,keep)

def keyword_score(query:str, text : str) -> float:
    query_words = tokenize(query)
    if not query_words:
        return 0.0

    found = Counter(
        word for word in re.findall(r"[a-z0-9]+", text.lower()) if word in query_words   #Extracts individual words from the document.Counts how many times each query word appears.
    )

    coverage = len(found) / len(query_words)
    repeats = min(sum(found.values()) - len(found), 10) * 0.08  #Rewards repeated occurrences of matching words.

    return 10.0* coverage - 5.0 + repeats

def tokenize(text:str) ->str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if len(word) >1 and word not in STOP_WORDS}

def sort_by_score(documents : List[Document], keep :int) -> List[Document]:
    ranked = sorted(documents, 
           key = lambda document : document.metadata.get("rerank_score", 0.0),
           reverse=True
    )

    return ranked[:keep]
