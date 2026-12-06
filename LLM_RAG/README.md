# LLM + RAG — PathMNIST

## 1. Project objective

This component implements a Retrieval-Augmented Generation (RAG) system designed to answer questions about the PathMNIST dataset and colorectal histology using scientific documents.

## 2. Technologies

- Python
- Ollama
- Qwen2.5 3B
- Nomic Embed Text
- FAISS
- LangChain
- PyPDF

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

## 5. Knowledge base

Place the following documents in the `LLM_RAG/documents` directory:

- colorectal_histology_2023.pdf
- kather_2019.pdf
- medmnist_v2.pdf
- normal_histology.pdf

Build the FAISS vector store:

```bash
python LLM_RAG/build_vector_store.py
```

## 6. Run the RAG assistant

```bash
python LLM_RAG/rag_pipeline.py
```

Enter a question in the terminal. Type `exit` to stop the application.

## 7. Evaluation

```bash
python LLM_RAG/evaluation_rag.py
```

The evaluation compares responses generated with and without RAG.

Three language models were explored: Gemma 3 1B, Llama 2 and Qwen2.5 3B.

Qwen2.5 3B was selected as a practical compromise between response quality and computational requirements.

## 8. Application integration

The RAG function can be imported into the main application:

```python
from LLM_RAG.rag_pipeline import ask_rag

answer, sources = ask_rag(question)
```

The function returns the generated answer and retrieved document references.

## 9. Limitations

- Sensitivity to question formulation.
- Incomplete coverage of some histological characteristics.
- Occasional incorrect interpretations of retrieved passages.
- Inconsistent inline citations.
- Response latency on CPU.
- Possible response truncation.

This system is intended for educational purposes only and must not be used for medical diagnosis.

## 10. Author

Khawla El Ouannass — LLM and RAG component.
