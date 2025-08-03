import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.prompts import PromptTemplate


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY not found in .env file.")

llm = ChatGroq(model="llama3-8b-8192", temperature=0.7)

memory = ConversationBufferMemory(memory_key="history", return_messages=True)

template = """
You are a helpful AI assistant with updated knowledge as of 2025.
You remember past conversation context for this session.

Conversation so far:
{history}

User: {input}
AI:
"""

prompt = PromptTemplate(input_variables=["history", "input"], template=template)

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt,
    verbose=False
)

print("💬 Chatbot is ready! Type 'exit' to quit.\n")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chatbot: Goodbye! 👋")
        break

    response = conversation.predict(input=user_input)
    print("Chatbot:", response)

 
    print("\n📝 Chat History:")
    for msg in memory.load_memory_variables({})["history"]:
        print(f"{msg.type.capitalize()}: {msg.content}")
    print("-" * 50)


