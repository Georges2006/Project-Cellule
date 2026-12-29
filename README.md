# PathMNIST Assistant

Gradio application for the IG.3513 Advanced Deep Learning project (ISEP). It combines, behind one
interface, the components developed by the team on the PathMNIST dataset (colorectal histology, 9 tissue classes):

| Component | Location |
|---|---|
| Traditional ML baseline (SVM, Random Forest, KNN, Decision Tree) | `*_best.joblib`, `Machine Learning.py` |
| CNN and fine-tuned ResNet-18 | `pathmnist-checkpoints/`, `Deep Learning.py`, `finetune_resnet18.py` |
| Conditional GAN | `gan_demo/` |
| LLM + RAG (Ollama, FAISS) | `LLM_RAG/` |

The modules above are used as they are. [LangChain](https://python.langchain.com) ties them together.

## Features

- **Classification.** Upload an image and compare the ML baseline, the CNN and the ResNet-18, next to the
  test-set metrics of every model.
- **Generation.** Enter a prompt that names a class. The GAN generates an image, which is then classified.
- **Question answering.** Ask about the current image or about a tissue class. The classifier output is added to
  the RAG query, and the answer is returned with its sources.
- **Assistant.** One input for image and text. A LangChain router picks the tools, and the interface shows each
  routing decision and tool call.
- **Generation evaluation.** Generates several images per class and reports how often each classifier returns the
  requested class.

## Orchestration

Each component is exposed as a LangChain tool: `classify_image`, `generate_patch` and `ask_domain_question`.
Routing rules are deterministic:

| Input | Tools called |
|---|---|
| Image | `classify_image` |
| Image and question | `classify_image`, then `ask_domain_question` |
| Text starting with "Generate", "Create", ... | `generate_patch` |
| Other text | `ask_domain_question` |

A failed tool stops the sequence and its error is shown, so no conclusion is drawn from a failed step. Before the
RAG call, a relevance check compares the question with the knowledge base and refuses questions outside the domain,
because the local LLM can otherwise answer without supporting documents.

## Setup

Python 3.12 is required.

```bash
git pull && git lfs pull        # models and checkpoints are stored with Git LFS
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

The RAG needs `LLM_RAG/vector_store/` (`index.faiss` and `index.pkl`). The folder is git-ignored. Rebuild it as
described in `LLM_RAG/README.md`, or copy it from a teammate.

## Run

```bash
ollama serve                    # in a separate terminal, if Ollama is not already running
python app.py                   # http://127.0.0.1:7860
```

The **System status** tab lists each component and the reason when one is unavailable.

## Notes

- Input sizes follow the training scripts: 128x128 for the ML models and 64x64 for the CNN and ResNet-18. Generated
  images are resized accordingly.
- `extract_features` and the CNN architecture are copied into `app.py`, because their original files run code at
  import time.
- The ML models were saved with scikit-learn 1.9.1, which `requirements.txt` pins.
- CNN and ResNet-18 test results are read from `dl_metrics.json` (same values as `Resultat_Test_DL.txt`). ML results
  are read from `Resultat_Test.txt`.
- Educational tool, not for medical diagnosis.
