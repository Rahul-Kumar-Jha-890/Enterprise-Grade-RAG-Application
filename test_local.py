from llm_client import get_chat_model, get_embedding_model

llm = get_chat_model()
embeddings = get_embedding_model()

response = llm.invoke(
    "Explain Retrieval Augmented Generation."
)

print("LLM RESPONSE:")
print(response.content)

vector = embeddings.embed_query("What is RAG?")

print("\nEMBEDDING DIMENSIONS:")
print(len(vector))