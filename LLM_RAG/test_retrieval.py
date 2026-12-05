from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# Chemin de la base vectorielle
index_path = Path(__file__).parent / "vector_store"

# Même modèle d'embedding
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Charger la base FAISS créée localement
vector_store = FAISS.load_local(
    str(index_path),
    embeddings,
    allow_dangerous_deserialization=True
)

# Question de test
question = "What are the nine tissue classes in PathMNIST?"

# Recherche des 3 passages les plus proches
results = vector_store.similarity_search(
    question,
    k=3
)

print("Question :", question)

# Affichage des passages récupérés
for i, doc in enumerate(results, start=1):

    print(f"\n--- Passage {i} ---")

    print(doc.page_content)

    print("\nSource :", Path(doc.metadata["source"]).name)

    print("Page :", doc.metadata["page"] + 1)