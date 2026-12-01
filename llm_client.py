from functools import lru_cache
from langchain_ollama import ChatOllama, OllamaEmbeddings
import config
    
#chat model does 2 jobs. writing alternate versions of user's qs and output final answer form retrieved chunks.
@lru_cache(maxsize=1)  #Prevents unnecessary repeated client initialization.
def get_chat_model() -> ChatOllama:  #LangChain class used to interact with OpenAI chat models.
    config.check_ollama_config()

    return ChatOllama(
        model=config.OLLAMA_CHAT_MODEL,
        temperature=config.LLM_TEMP,
        base_url=config.OLLAMA_BASE_URL,
        num_ctx=2048,
        num_predict=256
    )

@lru_cache(maxsize=1)
def get_embedding_model() -> OllamaEmbeddings:

        config.check_ollama_config()

        return OllamaEmbeddings(
            model=config.OLLAMA_EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL
    )