from langchain_ollama import OllamaEmbeddings

# Choix du modèle d'embedding
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Texte de test
text = "Colorectal adenocarcinoma"

# Conversion du texte en vecteur
vector = embeddings.embed_query(text)

# Affichage des résultats
print("Texte :", text)
print("Dimension du vecteur :", len(vector))
print("10 premières valeurs :", vector[:10])