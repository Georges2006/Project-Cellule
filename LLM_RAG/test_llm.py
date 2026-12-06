from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="gemma3:1b",
    temperature=0
)

question = "What is colorectal adenocarcinoma?"

response = llm.invoke(question)

print(response.content)