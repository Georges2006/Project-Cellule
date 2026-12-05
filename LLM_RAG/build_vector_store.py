from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from document_processing import chunks

# Chemin de sauvegarde
index_path = Path(__file__).parent / "vector_store"

# Modèle d'embedding
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Vérification des chunks
if not chunks:
    raise ValueError("Aucun chunk disponible.")

print("\nCréation de la base vectorielle...")

# Création de la base FAISS
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

# Sauvegarde de la base
vector_store.save_local(str(index_path))

print("Base FAISS créée avec succès.")
print("Nombre de vecteurs :", vector_store.index.ntotal)
print("Dimension :", vector_store.index.d)