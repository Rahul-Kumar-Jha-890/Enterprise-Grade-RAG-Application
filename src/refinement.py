#The job of this module is to take the retrieved and reranked document chunks, remove low-quality results, limit the amount 
# of context, and convert the remaining chunks into a format that can be passed to the LLM.
import logging
from typing import List, Tuple
from langchain_core.documents import Document
import config

logger = logging.getLogger(__name__)

#Identifies where a retrieved chunk came from
def describe_source(document: Document) ->str:   #document : a chunk with metadata from the ingestion step
   filename =  document.metadata.get("filename", " unknown file")
   page_number = document.metadata.get("page_number")

   if page_number :   #Checkes whether a page no exists.
       return f"{filename} = Page : {page_number}"
   
   return filename 


def drop_irrelevant(documents: List[Document]) -> List[Document]:
    relevant = [
        document
        for document in documents
        if document.metadata.get("rerank_score",0.0) >= config.MIN_RERANK_SCORE
    ]

    if not relevant and documents:   #This prevents the RAG pipeline from having no context at all.
        logger.info("All chunks scored below the threshold. Retrieveing best one.")
        return documents[:1]

    return relevant

#Controls how much text is sent to the LLM
def apply_context_budget(documents:List[Document]) -> List[Document] :
    selected : List[Document] = []
    used_chars = 0

    for document in documents:
        length = len(document.page_content)   #Calculates the number of characters in the current chunk.
        if used_chars + length > config.MAX_CONTEXT_CHARS:
            continue    #Skips that chunk if it exceeds the budget.
        selected.append(document)
        used_chars += length   #Updates the total character count.

#If no chunk fits the budget, it takes the first document and truncates its content to the maximum allowed characters.
    if not selected and documents:
        trimmed = Document(  #creates a new Document while preserving the original metadata.
            page_content = documents[0].page_content[:config.MAX_CONTEXT_CHARS],
            metadata = documents[0].metadata
        )   
        selected.append(trimmed)

    return selected

#Converts the selected document chunks into a single formatted string for the LLM.
def format_context(documents: List[Document]) -> str:
    blocks = []
    for number,document in enumerate (documents,start = 1):
        blocks.append(
            f"[{number} Source : {describe_source(document)}\n{document.page_content}]"
        )
    return  "\n\n".join(blocks)  #Combines all formatted chunks into one string, separated by two newline characters.

def refine_content(documents : List[Document]) -> Tuple[List[Document],str] :
    relevant = drop_irrelevant(documents)
    selected = apply_context_budget(relevant)
    return selected, format_context(selected)