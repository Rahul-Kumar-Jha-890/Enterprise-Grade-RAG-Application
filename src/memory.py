# This module manages conversation memory in your RAG application
import warnings 
warnings.filterwarnings("ignore")
from typing import List

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage,BaseMessage,HumanMessage
import config

#Creates an empty conversation history.
def create_memory() -> InMemoryChatMessageHistory:
    return InMemoryChatMessageHistory()  #creates an object that stores messages in RAM. msg lost when application restarts.

#Stores one complete conversation exchange.
def add_exchange(memory:InMemoryChatMessageHistory, question : str, answer : str) -> None:
    memory.add_user_message(question)
    memory.add_ai_message(answer)

#Retrieves only the most recent conversation messages.
def get_recent_messages(memory:InMemoryChatMessageHistory) -> List[BaseMessage]:
    return memory.messages[-(config.MEMORY_WINDOW * 2):]

#Converts stored conversation messages into readable text.
def format_history(memory:InMemoryChatMessageHistory) -> str:
    lines = []
    for message in get_recent_messages(memory):
        if isinstance(message, HumanMessage) :  #Checks whether the message came from the user.
            lines.append(f" User : {message.content}")  #Retrieves the actual message text.
        elif isinstance(message, AIMessage):
            lines.append(f" Assistant : {message.content[:300]}")   #To prevent consuming too many LLM tokens.

    return "\n".join(lines)  #Combines all messages into one string with line breaks.

def clear_memory(memory:InMemoryChatMessageHistory) -> None:
    memory.clear()