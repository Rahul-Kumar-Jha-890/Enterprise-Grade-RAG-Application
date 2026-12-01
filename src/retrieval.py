import logging
from typing import List, Dict,Tuple
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore
import config
from llm_client import get_chat_model

logger = logging.getLogger(__name__)

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite search queries for a document search engine.\n"
            "Given a user question, write {num_variants} alternative versions "
            "of it that use different wording or synonyms but keep the same "
            "meaning.\n"
            "If conversation history is given, make each version standalone by "
            "replacing words like 'it' or 'that policy' with the real subject.\n"
            "Return one query per line. No numbering, no extra text.",
        ),
        (
            "human",
            "Conversation history:\n{history}\n\nUser question: {question}",
        ),
    ]
)

def generate_query_variants(question : str, history:str="") -> List[str]:
    queries = [question]   #Creates a list containing the original question.

    try:
        chain = MULTI_QUERY_PROMPT | get_chat_model() | StrOutputParser()  #StrOutputParser() :Converts model output into a string
        response = chain.invoke(   #invoke() executes the chain by supplying values for the prompt variables.
            {
                "question" : question,
                "history" : history or "(None)",
                "num_variants" : config.NUM_QUERY_VARIANTS,
            }
        )

        for line in response.split("\n"):
           cleaned  =  line.strip(" -*123456789.").strip()   #Removes unwanted characters from the beginning and end of each line.

           if cleaned and cleaned.lower() != question.lower():
               queries.append(cleaned)

    except Exception as err:
        logger.warning("Multi query generation failed (%s). Using original query only.", err)

    return queries[:config.NUM_QUERY_VARIANTS + 1]  #Returns the original question plus the configured number of alternative queries at most

#Build BM25 Keyword retriever over the child chunks.
def build_keyword_retriever(children : List[Document]) -> BM25Retriever:
    retriever = BM25Retriever.from_documents(children)
    retriever.k = config.BM25_TOP_K
    return retriever
   
#Run one semantic(vector) search across the vector DB.
def search_vector_store(store: VectorStore, query:str, k:int) -> List[Document]:
    try:
        return store.similarity_search(query,k=k)
    except Exception as err:
        logger.warning("Vector searched failed for '%s' '%s': ", query , err)
        return []

#Run one keyword (BM25) search over the child chunks.
def search_keywords(retriever: BM25Retriever, query : str)-> List[Document]:
    try:
        return retriever.invoke(query)
    except Exception as err:
        logger.warning(f"Keyword searched failed for '%s' '%s': , query , err")

def fuse_results(ranked_lists: List[List[Document]], top_k:int) -> List[Document]:
    rrf_constant = 60

    scores : Dict[str,float] = {}   #Stores the combined RRF score of each chunk.
    documents : Dict[str, Document] = {}  #Stores the actual document associated with each chunk ID.

    for ranked_list in ranked_lists: 
        for position,document in enumerate (ranked_list):      #position = 0 , document = chunk_A
            chunk_id = document.metadata.get("chunk_id", document.page_content[:80])    #Get either the chunk_id or first 80 characters in the document.
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_constant + position)
            documents[chunk_id] = document   #Stores the actual document against its chunk ID.

    best_id = sorted(scores,key = lambda key : scores[key], reverse=True)[:top_k]  #Sorts using their RRF scores.
    return [documents[chunk_id] for chunk_id in best_id]

#This function coordinates both search methods.
def hybrid_retrieve(queries: List[str], store : VectorStore, keyword_retriever : BM25Retriever) ->List[Document]:
    ranked_lists : List[List[Document]] = []

    for query in queries:
        ranked_lists.append(search_vector_store(store,query,  config.VECTOR_TOP_K))
        ranked_lists.append(keyword_retriever   , query)

    return fuse_results(ranked_lists, config.HYBRID_TOP_K)


def recover_parents(parent_lookup : Dict[str, Document], children : List[Document])-> List[Document]:
    parents : List[Document] = []   #Stores the parent documents we retrieve.
    seen_parent_ids = set()  #Set is used to avoid duplication

    for child in children:
        parent_id = child.metadata.get("parent_id")   
        parent = parent_lookup.get(parent_id)   #parent_lookup is a dictionary mapping parent IDs to their original documents.

        if parent is None:   #If the parent document isn't found, skip this child and move to the next one.
            parent.append(child)
            continue
        if parent_id not in seen_parent_ids:
            seen_parent_ids.add(parent_id)
            parents.append(parent)

    return parents
        