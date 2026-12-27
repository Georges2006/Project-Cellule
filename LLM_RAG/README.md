# LLM + RAG — PathMNIST

## 1. Project objective

This component implements a Retrieval-Augmented Generation (RAG)
system designed to answer questions about the PathMNIST dataset
and colorectal histology using scientific documents.

## 2. Technologies

- Python
- Ollama
- Qwen2.5 3B
- Nomic Embed Text
- FAISS
- LangChain
- PyPDF
- Gradio

## 3. RAG configuration

| Parameter                | Value            |
| ------------------------ | ---------------- |
| LLM                      | Qwen2.5 3B       |
| Embedding model          | nomic-embed-text |
| Embedding dimension      | 768              |
| Number of PDF documents  | 4                |
| Number of pages          | 65               |
| Number of chunks         | 294              |
| Chunk size               | 1000             |
| Chunk overlap            | 200              |
| Top-k                    | 5                |
| Temperature              | 0                |
| Maximum generated tokens | 200              |
| Query expansion          | Enabled          |

## 4. Installation

Install Ollama and download the required models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Install the Python dependencies:

```bash
python -m pip install -r LLM_RAG/requirements.txt
```

Make sure Ollama is running before building the vector store
or launching the RAG assistant.

## 5. Knowledge base

### 5.1. Source documents

The knowledge base is constructed from four scientific PDF
documents related to colorectal histology and PathMNIST.

Download the documents from their original sources:

| Filename                      | Source                                                                                                                          |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| colorectal_histology_2023.pdf | [Scientific Reports, 2023](https://doi.org/10.1038/s41598-023-42357-x)                                                          |
| kather_2019.pdf               | [Kather et al., 2019](https://doi.org/10.1371/journal.pmed.1002730)                                                             |
| medmnist_v2.pdf               | [MedMNIST v2](https://arxiv.org/pdf/2110.14795v2)                                                                               |
| normal_histology.pdf          | [Duke University - GI Tract Notes](https://histology.oit.duke.edu/MBS/Videos/Histo/2015-Histo-GI-1/2015-Histo-GI-1_2-NOTES.pdf) |

Create the `LLM_RAG/documents` directory and place the
downloaded documents inside it.

Use the following filenames:

```text
LLM_RAG/
    documents/
        colorectal_histology_2023.pdf
        kather_2019.pdf
        medmnist_v2.pdf
        normal_histology.pdf
```

### 5.2. Build the vector store

Run the following command from the project root:

```bash
python LLM_RAG/build_vector_store.py
```

The script performs the following operations:

- Loads the PDF documents.
- Extracts their textual content.
- Splits the text into overlapping chunks.
- Generates embeddings using nomic-embed-text.
- Creates the FAISS vector store.
- Saves the vector store locally.

### 5.3. Persistent vector store

The generated FAISS vector store is saved in:

```text
LLM_RAG/
    vector_store/
        index.faiss
        index.pkl
```

The `index.faiss` file contains the vector index.

The `index.pkl` file contains the associated document
store, text chunks and metadata.

The vector store is persistent and does not need to be
rebuilt each time the RAG assistant is launched.

### 5.4. Reproducibility

The source documents and generated vector stores are
excluded from the public GitHub repository through
`.gitignore`, as redistribution rights have not been
confirmed for all source documents.

Users can reconstruct the knowledge base locally
using the provided source links and indexing script.

The reference vector store contains:

- 4 PDF documents
- 65 pages
- 294 chunks
- 768-dimensional embeddings

These values may vary depending on the versions
of the downloaded documents.

## 6. Run the RAG assistant

### Terminal interface

```bash
python LLM_RAG/rag_pipeline.py
```

Enter a question in the terminal.
Type `exit` to stop the application.

### Gradio interface

```bash
python LLM_RAG/app_rag.py
```

Open the local URL displayed in the terminal
to access the graphical interface.

## 7. Evaluation

```bash
python LLM_RAG/evaluation_rag.py
```

The evaluation compares responses generated with
and without RAG.

Three language models were explored:

- Gemma 3 1B
- Llama 2
- Qwen2.5 3B

Qwen2.5 3B was selected as a practical compromise
between response quality and computational requirements.

## 8. Application integration

The RAG function can be imported into the main application:

```python
from LLM_RAG.rag_pipeline import ask_rag

answer, sources = ask_rag(question)
```

The function returns the generated answer and retrieved
document references.

## 9. Limitations

- Sensitivity to question formulation.
- Incomplete coverage of some histological characteristics.
- Occasional incorrect interpretations of retrieved passages.
- Inconsistent inline citations.
- Response latency on CPU.
- Possible response truncation.

This system is intended for educational purposes only
and must not be used for medical diagnosis.

## 10. Author

Khawla El Ouannass — LLM and RAG component.
