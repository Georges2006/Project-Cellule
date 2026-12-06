from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Chemin du dossier contenant les PDF
documents_path = Path(__file__).parent / "documents"

documents = []

# Parcourir les fichiers PDF
for file in documents_path.glob("*.pdf"):

    loader = PyPDFLoader(str(file))
    pages = loader.load()

    documents.extend(pages)

    print(f"Fichier chargé : {file.name}")
    print(f"Nombre de pages : {len(pages)}")

print(f"\nNombre total de pages : {len(documents)}")

# Afficher un extrait du premier document
if documents:
    print("\nExtrait du document :")
    print(documents[0].page_content[:1000])
else:
    print("Aucun PDF trouvé.")
# Découpage des documents en chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"\nNombre total de chunks : {len(chunks)}")

# Afficher le premier chunk
if chunks:
    print("\nPremier chunk :")
    print(chunks[0].page_content)

    print("\nMetadata :")
    print(chunks[0].metadata)