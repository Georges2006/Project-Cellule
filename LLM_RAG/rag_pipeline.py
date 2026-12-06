from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate


# 1. Chemin de la base vectorielle

index_path = Path(__file__).parent / "vector_store"


# 2. Modele d'embedding

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 3. Chargement de la base vectorielle FAISS
# Utiliser uniquement notre propre index local de confiance

vector_store = FAISS.load_local(
    str(index_path),
    embeddings,
    allow_dangerous_deserialization=True
)


# 4. Initialisation du LLM

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    num_predict=200
)


# 5. Definition du prompt

prompt = ChatPromptTemplate.from_template("""
You are an educational assistant specialized
in colorectal histology and the PathMNIST dataset.

Follow these rules:

1. Answer using only the provided context.
2. Provide concise, accurate and structured answers.
3. Use full tissue class names and abbreviations.
4. Cite supporting passages using [1], [2], etc.
5. If the context is insufficient, answer:
   "The available documents do not contain
   enough information to answer this question."
6. Do not invent information or references.
7. Do not provide medical diagnoses.
8. Answer in English.
9. Limit your answer to 100 words.
10. Do not include unrelated information.
11. Do not generalize individual experimental results.
12. Distinguish tissue characteristics from
    classifier performance.

Context:
{context}

Question:
{question}

Answer:
""")


# 6. Creation de la chaine LangChain

chain = prompt | llm


# 7. Fonction principale du RAG

def ask_rag(question):

    # Enrichissement de la requete (Query Expansion)

    search_query = (
        "PathMNIST colorectal histology tissue classes. "
        + question
    )

    # Recherche des 5 passages les plus pertinents

    results = vector_store.similarity_search(
        search_query,
        k=5
    )

    # Construction du contexte

    context = "\n\n".join(
        f"[{i}] {doc.page_content}"
        for i, doc in enumerate(results, start=1)
    )

    # Generation de la reponse

    response = chain.invoke({
        "context": context,
        "question": question
    })

    answer = response.content

    # Preparation des sources

    sources = []

    for i, doc in enumerate(results, start=1):

        source = Path(doc.metadata["source"]).name
        page = doc.metadata["page"] + 1

        sources.append(
            f"[{i}] {source} - Page {page}"
        )

    # Retourner la reponse et les sources
    # pour faciliter l'integration avec Gradio

    return answer, sources


# 8. Interaction avec l'utilisateur

if __name__ == "__main__":

    print("=" * 60)
    print("PathMNIST - LLM + RAG Assistant")
    print("Model: Qwen2.5 3B")
    print("Type 'exit' to quit.")
    print("=" * 60)

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        answer, sources = ask_rag(question)

        print("\nQuestion :", question)

        print("\nReponse RAG :")
        print(answer)

        print("\nSources recuperees :")

        for source in sources:
            print(source)

        print("-" * 60)