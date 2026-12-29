"""
PathMNIST Assistant: Gradio application
IG.3513 Advanced Deep Learning, ISEP

The application combines the four components of the project behind one interface:

    Traditional ML baseline + CNN + ResNet-18   (classification)
    Conditional GAN                              (gan_demo/)
    LLM + RAG with Ollama and FAISS              (LLM_RAG/)

LangChain integrates them: each component is exposed as a tool, a rule-based router
selects the tools for a request, and a runnable chain plans and executes them.

Scenarios
    A  Classification: baseline ML vs CNN vs ResNet-18, with test-set metrics.
    B  Generation: text prompt -> GAN -> classification of the generated image.
    C  Question answering: the classifier output is injected into the RAG query,
       and the analysed (A) or generated (B) image is the shared context.

Teammates' modules are used as they are:
    *.joblib and *.pt files   loaded from disk (git pull + git lfs pull)
    gan_demo/pathmnist_gan.py GANImageGenerator
    LLM_RAG/rag_pipeline.py   ask_rag
extract_features and the CNN architecture are copied here because their source files
run code at import time (dataset loading, CSV export).

Input sizes follow the training scripts: ML 128x128, CNN and ResNet-18 64x64.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import skimage.color
import skimage.util
import torch
import torch.nn as nn
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool, ToolException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import entropy as scipy_entropy
from skimage.feature import graycomatrix, graycoprops
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, ToTensor

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "pathmnist-checkpoints"
GAN_DIR = ROOT / "gan_demo"
RAG_DIR = ROOT / "LLM_RAG"
for _path in (GAN_DIR, RAG_DIR):
    sys.path.insert(0, str(_path))

# Label order of medmnist.INFO["pathmnist"]["label"]; abbreviations follow Kather et al. (2019)
CLASS_NAMES = [
    "Adipose", "Background", "Debris", "Lymphocytes", "Mucus", "Smooth Muscle",
    "Normal Colon Mucosa", "Cancer-Associated Stroma", "Colorectal Adenocarcinoma Epithelium",
]
CLASS_ABBR = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
N_CLASSES = len(CLASS_NAMES)

FEATURE_COLUMNS = [
    "Mean_R", "Mean_G", "Mean_B", "Std_R", "Std_G", "Std_B",
    "GLCM_Contrast", "GLCM_Homogeneity", "GLCM_Energy", "Entropy",
]

SYSTEM_STATUS: dict[str, tuple[bool, str]] = {}


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def _check_file(path: Path) -> str | None:
    """Return None if the file is usable, otherwise the reason it is not."""
    if not path.exists():
        return "file not found"
    if _is_lfs_pointer(path):
        return "Git LFS pointer (run `git lfs pull`)"
    return None


# --- Feature extraction (mirrors Extractions_Caractéristiques.py) ------------

def extract_features(image: np.ndarray) -> pd.DataFrame:
    """Ten colour and texture features of a 128x128 RGB uint8 image, as a one-row DataFrame."""
    gray_uint8 = skimage.util.img_as_ubyte(skimage.color.rgb2gray(image))
    R, G, B = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    glcm = graycomatrix(gray_uint8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    hist, _ = np.histogram(gray_uint8, bins=256, range=(0, 256))
    return pd.DataFrame([{
        "Mean_R": R.mean(), "Mean_G": G.mean(), "Mean_B": B.mean(),
        "Std_R": R.std(), "Std_G": G.std(), "Std_B": B.std(),
        "GLCM_Contrast": graycoprops(glcm, "contrast")[0, 0],
        "GLCM_Homogeneity": graycoprops(glcm, "homogeneity")[0, 0],
        "GLCM_Energy": graycoprops(glcm, "energy")[0, 0],
        "Entropy": scipy_entropy(hist / hist.sum()),
    }], columns=FEATURE_COLUMNS)


def _resize(pil_image: Image.Image, size: int) -> np.ndarray:
    return np.array(pil_image.convert("RGB").resize((size, size), Image.BILINEAR))


# --- Traditional ML models ---------------------------------------------------

_ML_FILES = {
    "SVM": "svm_best.joblib",
    "Random Forest": "rf_best.joblib",
    "KNN": "knn_best.joblib",
    "Decision Tree": "tree_best.joblib",
}
ml_models: dict = {}
for _name, _fname in _ML_FILES.items():
    _problem = _check_file(ROOT / _fname)
    if _problem is None:
        try:
            ml_models[_name] = joblib.load(ROOT / _fname)
            SYSTEM_STATUS[f"ML · {_name}"] = (True, "loaded")
        except Exception as e:
            SYSTEM_STATUS[f"ML · {_name}"] = (False, f"load failed: {e}")
    else:
        SYSTEM_STATUS[f"ML · {_name}"] = (False, _problem)
ML_CHOICES = list(ml_models)


# --- CNN (mirrors Deep Learning.py and predict_cnn.py) ------------------------

cnn_model = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
    nn.Flatten(start_dim=1),
    nn.Linear(32 * 16 * 16, N_CLASSES),
)
_cnn_transform = ToTensor()

# --- ResNet-18 (mirrors finetune_resnet18.py and evaluate_resnet18.py) --------

resnet_model = resnet18(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, N_CLASSES)
_resnet_transform = Compose([
    ToTensor(),
    Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def _load_checkpoint(model: nn.Module, filename: str, label: str) -> bool:
    path = CHECKPOINT_DIR / filename
    problem = _check_file(path)
    if problem is None:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            SYSTEM_STATUS[label] = (True, f"loaded (epoch {ckpt.get('epoch', '?')})")
            return True
        except Exception as e:
            problem = f"load failed: {e}"
    SYSTEM_STATUS[label] = (False, problem)
    return False


CNN_READY = _load_checkpoint(cnn_model, "best_cnn_10epochs.pt", "DL · CNN")
RESNET_READY = _load_checkpoint(resnet_model, "best_resnet18.pt", "DL · ResNet-18")


# --- Conditional GAN (gan_demo/) ----------------------------------------------

gan_generator = None
class_from_prompt = None
try:
    _problem = _check_file(GAN_DIR / "pathmnist-cgan-64.pt")
    if _problem:
        raise RuntimeError(_problem)
    from pathmnist_gan import GANImageGenerator  # type: ignore
    from pathmnist_generator import class_from_prompt  # type: ignore

    gan_generator = GANImageGenerator(GAN_DIR / "pathmnist-cgan-64.pt")
    SYSTEM_STATUS["GAN"] = (True, f"loaded ({gan_generator.size}x{gan_generator.size})")
except Exception as e:
    SYSTEM_STATUS["GAN"] = (False, str(e))


# --- LLM + RAG (LLM_RAG/) -----------------------------------------------------

ask_rag = None
try:
    if not (RAG_DIR / "vector_store" / "index.faiss").exists():
        raise RuntimeError(
            "LLM_RAG/vector_store/ not found (it is git-ignored; rebuild it with "
            "`python LLM_RAG/build_vector_store.py`, see LLM_RAG/README.md)"
        )
    from rag_pipeline import ask_rag  # type: ignore

    SYSTEM_STATUS["RAG"] = (True, "loaded (requires a running Ollama server)")
except Exception as e:
    SYSTEM_STATUS["RAG"] = (False, str(e))


# --- Prediction ----------------------------------------------------------------

def _proba_dict(probs) -> dict[str, float]:
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(N_CLASSES)}


def _predict_ml(image_128: np.ndarray, name: str):
    model = ml_models[name]
    features = extract_features(image_128)
    label = CLASS_NAMES[int(model.predict(features)[0])]
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = _proba_dict(model.predict_proba(features)[0])
        except Exception:
            proba = None
    return label, proba


def _predict_torch(model: nn.Module, transform, image_64: np.ndarray):
    tensor = transform(Image.fromarray(image_64)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].numpy()
    return CLASS_NAMES[int(probs.argmax())], _proba_dict(probs)


def classify_all(pil_image: Image.Image, ml_name: str) -> dict[str, tuple[str, dict | None]]:
    """Return {model name: (label, class probabilities or None)} for every available model."""
    results: dict[str, tuple[str, dict | None]] = {}
    if ml_name in ml_models:
        results[ml_name] = _predict_ml(_resize(pil_image, 128), ml_name)
    dl_image = _resize(pil_image, 64)
    if CNN_READY:
        results["CNN"] = _predict_torch(cnn_model, _cnn_transform, dl_image)
    if RESNET_READY:
        results["ResNet-18"] = _predict_torch(resnet_model, _resnet_transform, dl_image)
    return results


def results_available(ml_name: str | None) -> bool:
    return ml_name in ml_models or CNN_READY or RESNET_READY


def _abbr(label: str) -> str:
    return CLASS_ABBR[CLASS_NAMES.index(label)]


def _build_context(results: dict, ml_name: str, source: str, intended: str | None = None):
    """Context shared with the Q&A. The ResNet-18 prediction is the reference (then CNN, then ML)."""
    for model_name in ("ResNet-18", "CNN", ml_name):
        if model_name in results:
            label, proba = results[model_name]
            confidence = proba[label] if proba else None
            return {"label": label, "model": model_name, "confidence": confidence,
                    "source": source, "intended": intended}
    return None


def _context_banner(ctx) -> str:
    if not ctx:
        return "No image analysed yet. Questions will rely on the knowledge base only."
    origin = "Uploaded image" if ctx["source"] == "upload" else "GAN-generated image"
    conf = f", confidence {ctx['confidence']:.0%}" if ctx["confidence"] is not None else ""
    return (f"**Current image:** {origin}, classified as **{ctx['label']}** "
            f"({_abbr(ctx['label'])}) by {ctx['model']}{conf}.")


# --- Test-set metrics ------------------------------------------------------------

def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _read_ml_metrics() -> dict[str, dict]:
    """Parse Resultat_Test.txt (scikit-learn reports written by the ML part of the project)."""
    path = ROOT / "Resultat_Test.txt"
    metrics: dict[str, dict] = {}
    if not path.exists():
        return metrics
    text = path.read_text(encoding="utf-8")
    for block in re.finditer(r"=====\s*(.+?)\s*-\s*TEST\s*=====(.*?)(?======|\Z)", text, re.S):
        acc = re.search(r"^\s*accuracy\s+([\d.]+)", block.group(2), re.M)
        macro = re.search(r"^\s*macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", block.group(2), re.M)
        if acc and macro:
            metrics[block.group(1).strip()] = {
                "accuracy": float(acc.group(1)), "precision": float(macro.group(1)),
                "recall": float(macro.group(2)), "f1": float(macro.group(3)),
            }
    return metrics


def _read_dl_metrics() -> dict[str, dict]:
    """Read dl_metrics.json (CNN and ResNet-18 test results, see Resultat_Test_DL.txt)."""
    try:
        return json.loads((ROOT / "dl_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def metrics_table() -> pd.DataFrame:
    ml, dl = _read_ml_metrics(), _read_dl_metrics()
    rows = []
    for name in ("SVM", "Random Forest", "KNN", "Decision Tree"):
        m = ml.get(name, {})
        rows.append([name, "Traditional ML", "128x128", _fmt(m.get("accuracy")), _fmt(m.get("precision")),
                     _fmt(m.get("recall")), _fmt(m.get("f1"))])
    for name in ("CNN", "ResNet-18"):
        m = dl.get(name, {})
        rows.append([name, "Deep learning", "64x64", _fmt(m.get("accuracy")), _fmt(m.get("macro_precision")),
                     _fmt(m.get("macro_recall")), _fmt(m.get("macro_f1"))])
    return pd.DataFrame(rows, columns=["Model", "Type", "Input", "Accuracy",
                                       "Precision (macro)", "Recall (macro)", "F1 (macro)"])


# --- Scenario A: classification --------------------------------------------------

def _predictions_md(results: dict) -> str:
    rows = ["| Model | Prediction | Confidence |", "|---|---|---|"]
    for name, (label, proba) in results.items():
        conf = f"{proba[label]:.1%}" if proba else "n/a"
        rows.append(f"| {name} | **{label}** ({_abbr(label)}) | {conf} |")
    labels = {label for label, _ in results.values()}
    if len(results) > 1:
        verdict = ("All models agree." if len(labels) == 1
                   else "The models disagree. See the test-set metrics below to weigh each prediction.")
    else:
        verdict = ""
    return "### Predictions\n\n" + "\n".join(rows) + (f"\n\n{verdict}" if verdict else "")


def run_classification(pil_image, ml_name, ctx):
    if pil_image is None:
        return "", None, None, None, None, _context_banner(None)
    out, err = call_tool("classify_image", image=pil_image, ml_name=ml_name)
    if err:
        return f"**Error:** {err}", None, None, None, ctx, _context_banner(ctx)
    results, new_ctx = out["results"], out["ctx"]
    ml_p = results.get(ml_name, (None, None))
    return (_predictions_md(results), ml_p[1] or ml_p[0], results.get("CNN", (None, None))[1],
            results.get("ResNet-18", (None, None))[1], new_ctx, _context_banner(new_ctx))


# --- Scenario B: generation + classification ------------------------------------

def _generation_md(intended: str, results: dict) -> str:
    rows = ["| Model | Prediction | Matches the prompt |", "|---|---|---|"]
    for name, (label, _) in results.items():
        rows.append(f"| {name} | **{label}** | {'Yes' if label == intended else 'No'} |")
    return (f"### Requested class: **{intended}** ({_abbr(intended)})\n\n" + "\n".join(rows) +
            "\n\nA correct prediction shows that the classifier recognises the image, "
            "not that the image is realistic. See the *Generation evaluation* tab for success rates.")


def run_generation(prompt, seed, ml_name, ctx):
    prompt = (prompt or "").strip()
    out, err = call_tool("generate_patch", prompt=prompt,
                         seed=None if seed is None else int(seed), ml_name=ml_name)
    if err:
        return prompt, None, f"**Error:** {err}", None, ctx, _context_banner(ctx)
    return (prompt, out["image"], _generation_md(out["intended"], out["results"]),
            out["results"].get("ResNet-18", (None, None))[1], out["ctx"], _context_banner(out["ctx"]))


def evaluate_generation(samples_per_class, first_seed, ml_name, progress=gr.Progress()):
    """Generate several images per class and report how often each model returns the requested class."""
    if gan_generator is None:
        return f"**Error:** GAN unavailable: {SYSTEM_STATUS['GAN'][1]}", None, None
    n, seed0 = int(samples_per_class), int(first_seed or 0)
    models: list[str] = []
    hits: dict[str, list[int]] = {}
    gallery = []
    for ci, name in enumerate(CLASS_NAMES):
        prompt = f"Generate a histology patch for {name.lower()}"
        for k in range(n):
            progress((ci * n + k) / (N_CLASSES * n), desc=f"{name} ({k + 1}/{n})")
            out, err = call_tool("generate_patch", prompt=prompt, seed=seed0 + k, ml_name=ml_name)
            if err:
                return f"**Error:** {err}", None, None
            for model, (label, _) in out["results"].items():
                if model not in hits:
                    models.append(model)
                    hits[model] = [0] * N_CLASSES
                hits[model][ci] += int(label == name)
            if k == 0:
                shown = out["results"].get("ResNet-18") or next(iter(out["results"].values()))
                gallery.append((out["image"], f"{name} → {shown[0]}"))
    rows = []
    for ci, name in enumerate(CLASS_NAMES):
        rows.append([f"{name} ({CLASS_ABBR[ci]})"] + [f"{hits[m][ci]}/{n}" for m in models])
    total = N_CLASSES * n
    rows.append(["Overall"] + [f"{sum(hits[m])}/{total} ({sum(hits[m]) / total:.0%})" for m in models])
    summary = (f"### Generation success rate\n\n{n} images per class, seeds {seed0} to {seed0 + n - 1}, "
               f"{total} images in total. Each cell is the number of generated images that a model "
               f"assigns to the requested class.\n\nThis measures whether the classifiers recognise the "
               f"intended class, which is different from whether the generated images look realistic.")
    return summary, pd.DataFrame(rows, columns=["Requested class"] + models), gallery


# --- Scenario C: question answering ----------------------------------------------

def build_rag_question(question: str, ctx) -> str:
    """Prefix the question with the classifier output so that retrieval and answer are grounded on it."""
    question = question.strip()
    if not ctx:
        return question
    abbr = _abbr(ctx["label"])
    nature = ("a synthetic patch generated by a GAN and then classified"
              if ctx["source"] == "generated" else "an uploaded histology patch")
    conf = f" with {ctx['confidence']:.0%} confidence" if ctx["confidence"] is not None else ""
    preface = (f"Context: {nature}; the {ctx['model']} classifier predicted the tissue class "
               f"'{ctx['label']}' ({abbr}){conf}.")
    if not question:
        question = (f"What are the histological characteristics of {ctx['label']} ({abbr}) tissue "
                    f"and how does it differ from similar PathMNIST classes?")
    return f"{preface} {question}"


# Phrase imposed by the prompt of rag_pipeline.py when the retrieved context is insufficient
NO_EVIDENCE = "do not contain enough information"


def _format_rag(out: dict) -> tuple[str, str]:
    """Answer and sources to display, with an explicit notice when the evidence is insufficient."""
    if out.get("off_topic"):
        return out["answer"], ""
    sources = "\n".join(out["sources"])
    if out["grounded"]:
        return out["answer"], sources
    return ("Insufficient evidence: the knowledge base does not support a reliable answer.\n\n"
            + out["answer"]), "Closest passages (not conclusive):\n" + sources


def run_question(question, ctx):
    if not (question or "").strip() and not ctx:
        return "Ask a question, or analyse an image first.", "", ""
    out, err = call_tool("ask_domain_question", question=question or "", ctx=ctx)
    if err:
        return f"Error: {err}", "", ""
    answer, sources = _format_rag(out)
    return answer, sources, out["query"]


# --- LangChain orchestration -------------------------------------------------------
# The project components are exposed as LangChain tools:
#   classify_image        traditional ML baseline + CNN + ResNet-18
#   generate_patch        conditional GAN, then the same classifiers
#   ask_domain_question   RAG (Ollama + FAISS), grounded on the classifier output
# A rule-based router selects the tools, and a runnable chain plans then executes them.

class _ClassifyArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    image: Any = Field(description="PIL image of a colorectal histology patch")
    ml_name: str | None = Field(
        default=None, description="Traditional ML baseline: SVM, Random Forest, KNN or Decision Tree")


class _GenerateArgs(BaseModel):
    prompt: str = Field(description="Text prompt containing exactly one PathMNIST class name")
    seed: int | None = Field(default=None, description="Random seed (None for a random sample)")
    ml_name: str | None = Field(
        default=None, description="Traditional ML baseline used to classify the generated image")


class _AskArgs(BaseModel):
    question: str = Field(description="Question about the tissue class or the image")
    ctx: dict | None = Field(default=None, description="Classifier output for the current image, if any")


def _classify_image(image, ml_name=None):
    if not results_available(ml_name):
        raise ToolException("No model available (see the System status tab; `git lfs pull` is probably needed).")
    results = classify_all(image, ml_name)
    return {"results": results, "ctx": _build_context(results, ml_name, "upload")}


def _generate_patch(prompt, seed=None, ml_name=None):
    if gan_generator is None:
        raise ToolException(f"GAN unavailable: {SYSTEM_STATUS['GAN'][1]}")
    try:
        intended_idx = class_from_prompt(prompt)
    except ValueError as e:
        raise ToolException(str(e)) from e
    if seed is not None and not 0 <= seed <= 2**32 - 1:
        raise ToolException("The seed must be between 0 and 4,294,967,295.")
    if not results_available(ml_name):
        raise ToolException("No classifier available (see the System status tab).")
    image = gan_generator.generate_image(prompt, seed=seed)
    results = classify_all(image, ml_name)
    intended = CLASS_NAMES[intended_idx]
    return {"image": image, "intended": intended, "results": results,
            "ctx": _build_context(results, ml_name, "generated", intended=intended)}


# Relevance guard. The local LLM (qwen2.5:3b) sometimes answers outside the documents despite its
# prompt (for example "capital of France" -> "Paris"). Before calling the RAG, check that the question
# is close to the knowledge base (L2 distance of the best FAISS passage) or that it mentions a class or
# a domain term. The threshold was set on about 25 test questions: in-domain questions scored 0.76 at most
# and out-of-domain ones 0.98 at least. Very short questions such as "What does TUM mean?" score higher,
# which is why the keyword rule exists.
RELEVANCE_MAX_DISTANCE = 0.9
OFF_TOPIC_MESSAGE = ("This question is outside the scope of the knowledge base (colorectal histology and PathMNIST). "
                     "No answer is generated, to avoid an unsupported statement.")
_DOMAIN_NAMES = re.compile(
    r"\b(?:" + "|".join(re.escape(c.lower()) for c in CLASS_NAMES) +
    r"|pathmnist|medmnist|histolog\w*|colorectal|kather|tissues?|cells?|patch(?:es)?"
    r"|classif\w*|predict\w*|confus\w*)\b",
    re.I)
_DOMAIN_ABBR = re.compile(r"\b(?:" + "|".join(CLASS_ABBR) + r")\b")  # case-sensitive: "BACK" is not "back"


def _in_domain(question: str) -> bool:
    if _DOMAIN_NAMES.search(question) or _DOMAIN_ABBR.search(question):
        return True
    import rag_pipeline  # already loaded by `from rag_pipeline import ask_rag`; reuse its FAISS index
    distance = rag_pipeline.vector_store.similarity_search_with_score(question, k=1)[0][1]
    return distance <= RELEVANCE_MAX_DISTANCE


def _ask_domain_question(question, ctx=None):
    if ask_rag is None:
        raise ToolException(f"RAG unavailable: {SYSTEM_STATUS['RAG'][1]}")
    enriched = build_rag_question(question, ctx)
    try:
        if question.strip() and not _in_domain(question):
            return {"answer": OFF_TOPIC_MESSAGE, "sources": [], "query": enriched, "grounded": False, "off_topic": True}
        answer, sources = ask_rag(enriched)
    except Exception as e:
        raise ToolException(
            f"RAG call failed ({type(e).__name__}). Check that Ollama is running (`ollama serve`) and that "
            f"`qwen2.5:3b` and `nomic-embed-text` are installed. Details: {e}") from e
    # Paths stored in the index may come from another machine (e.g. C:\Users\...): keep the file name only.
    sources = [re.sub(r"[^\s\[\]]*[\\/]([^\\/\s]+\.pdf)", r"\1", src) for src in sources]
    return {"answer": answer, "sources": sources, "query": enriched,
            "grounded": NO_EVIDENCE not in answer.lower()}


TOOLS: dict[str, StructuredTool] = {t.name: t for t in (
    StructuredTool.from_function(
        func=_classify_image, name="classify_image", args_schema=_ClassifyArgs,
        description="Classify a histology image with the ML baseline, the CNN and the ResNet-18, and compare them."),
    StructuredTool.from_function(
        func=_generate_patch, name="generate_patch", args_schema=_GenerateArgs,
        description="Generate a synthetic histology patch of a given class with the GAN, then classify it."),
    StructuredTool.from_function(
        func=_ask_domain_question, name="ask_domain_question", args_schema=_AskArgs,
        description="Answer a domain question with RAG over the knowledge base, grounded on the classifier output."),
)}
SYSTEM_STATUS["LangChain"] = (True, f"{len(TOOLS)} tools: " + ", ".join(TOOLS))


def call_tool(name: str, **kwargs):
    """Invoke a tool. Return (output, None) or (None, readable error message)."""
    try:
        return TOOLS[name].invoke(kwargs), None
    except ToolException as e:
        return None, str(e)
    except Exception as e:
        logging.exception("Tool %s failed", name)
        return None, f"Unexpected error in tool `{name}` ({type(e).__name__}): {e}"


# Routing rules. They are deterministic, so a given input always triggers the same tools.
_GENERATION_REQUEST = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+|i want(?: you to)?\s+)?"
    r"(?:generate|create|synthesi[sz]e|produce|draw)\b", re.I)


def route_request(text: str, image) -> tuple[list[str], str]:
    """Choose the sequence of tools from the presence of an image and the shape of the text."""
    text = (text or "").strip()
    if image is not None and text:
        return (["classify_image", "ask_domain_question"],
                "image and question: classify, then answer with RAG grounded on the prediction")
    if image is not None:
        return ["classify_image"], "image only: classify with the ML baseline, CNN and ResNet-18"
    if text and _GENERATION_REQUEST.match(text):
        return ["generate_patch"], "generation request: generate with the GAN, then classify the image"
    if text:
        return ["ask_domain_question"], "text question: answer with RAG (grounded on the current image if there is one)"
    return [], "no input"


def _plan_step(req: dict) -> dict:
    plan, reason = route_request(req.get("text"), req.get("image"))
    return {**req, "plan": plan, "trace": [f"**Routing:** {reason}"]}


def _execute_step(state: dict) -> dict:
    out = {"trace": list(state["trace"]), "ctx": state.get("ctx"), "image": None,
           "predictions": "", "answer": "", "sources": ""}
    if not state["plan"]:
        out["trace"].append("Provide an image and/or a text.")
        return out
    ml_name, text = state.get("ml_name"), (state.get("text") or "").strip()
    for tool in state["plan"]:
        if tool == "classify_image":
            res, err = call_tool(tool, image=state["image"], ml_name=ml_name)
        elif tool == "generate_patch":
            seed = state.get("seed")
            res, err = call_tool(tool, prompt=text, seed=None if seed is None else int(seed), ml_name=ml_name)
        else:
            res, err = call_tool(tool, question=text, ctx=out["ctx"])
        if err:  # stop here: no conclusion is drawn from a failed step
            out["trace"].append(f"`{tool}` failed: {err}")
            break
        if tool == "classify_image":
            out["ctx"], out["predictions"] = res["ctx"], _predictions_md(res["results"])
            out["trace"].append(f"`{tool}` done: {len(res['results'])} models queried")
        elif tool == "generate_patch":
            out["ctx"], out["image"] = res["ctx"], res["image"]
            out["predictions"] = _generation_md(res["intended"], res["results"])
            out["trace"].append(f"`{tool}` done: requested class {res['intended']}")
        else:
            out["answer"], out["sources"] = _format_rag(res)
            out["trace"].append(f"`{tool}` done: " + ("answer grounded in the documents" if res["grounded"]
                                                      else "insufficient evidence, reported to the user"))
    return out


# Planning (routing) followed by execution of the selected tools
ORCHESTRATOR = RunnableLambda(_plan_step, name="route_request") | RunnableLambda(_execute_step, name="execute_tools")


def run_assistant(text, image, ml_name, seed, ctx):
    r = ORCHESTRATOR.invoke({"text": text, "image": image, "ml_name": ml_name, "seed": seed, "ctx": ctx})
    return ("\n\n".join(r["trace"]), r["predictions"], r["image"], r["answer"], r["sources"],
            r["ctx"], _context_banner(r["ctx"]))


# --- System status ------------------------------------------------------------------

def status_md() -> str:
    lines = ["| Component | Status | Detail |", "|---|---|---|"]
    for name, (ok, detail) in SYSTEM_STATUS.items():
        lines.append(f"| {name} | {'Ready' if ok else 'Unavailable'} | {detail} |")
    return "\n".join(lines)


# --- Interface ------------------------------------------------------------------------

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="slate", neutral_hue="slate", radius_size="md")
CSS = """
.app-header { border-bottom: 1px solid #e2e8f0; padding: 6px 0 14px; margin-bottom: 10px; }
.app-header h1 { font-size: 1.7rem; font-weight: 650; margin: 0; color: #0f172a; }
.app-header p { margin: 4px 0 0; color: #475569; }
.context-banner { border-left: 3px solid #2563eb; background: #f1f5f9; padding: 8px 14px; border-radius: 6px; }
.app-footer { color: #64748b; font-size: 0.85rem; text-align: center; padding-top: 8px; }
"""
EXAMPLE_PROMPTS = [[f"Generate a histology patch for {c.lower()}"] for c in CLASS_NAMES]

with gr.Blocks(title="PathMNIST Assistant") as demo:
    ctx_state = gr.State(None)

    gr.HTML(
        '<div class="app-header"><h1>PathMNIST Assistant</h1>'
        "<p>Colorectal histology: classification, image generation and question answering "
        "in a single application.</p></div>"
    )

    with gr.Tabs():
        with gr.Tab("Classification"):
            with gr.Row():
                with gr.Column(scale=1):
                    a_image = gr.Image(type="pil", label="Histology image")
                    a_ml = gr.Dropdown(ML_CHOICES, value=ML_CHOICES[0] if ML_CHOICES else None,
                                       label="Traditional ML baseline")
                with gr.Column(scale=2):
                    a_md = gr.Markdown()
                    with gr.Row():
                        a_ml_p = gr.Label(label="Baseline ML", num_top_classes=3)
                        a_cnn_p = gr.Label(label="CNN", num_top_classes=3)
                        a_res_p = gr.Label(label="ResNet-18", num_top_classes=3)
            with gr.Accordion("Test-set performance of each model", open=True):
                gr.Dataframe(value=metrics_table(), interactive=False, wrap=True)

        with gr.Tab("Generation"):
            with gr.Row():
                with gr.Column(scale=1):
                    b_prompt = gr.Textbox(
                        label="Prompt", lines=2, value="Generate a histology patch for smooth muscle",
                        info="The prompt must contain exactly one PathMNIST class name.")
                    b_seed = gr.Number(label="Seed", value=100, precision=0,
                                       info="Clear the field for a random sample.")
                    b_btn = gr.Button("Generate and classify", variant="primary")
                    gr.Examples(EXAMPLE_PROMPTS, inputs=[b_prompt], label="Example prompts")
                with gr.Column(scale=1):
                    b_used = gr.Textbox(label="Prompt used", interactive=False)
                    b_image = gr.Image(label="Generated image", type="pil", interactive=False, height=300)
                    b_md = gr.Markdown()
                    b_res_p = gr.Label(label="ResNet-18", num_top_classes=3)

        with gr.Tab("Assistant"):
            gr.Markdown(
                "A single entry point. The LangChain router selects the tools from the image and the text: "
                "an image is classified, an image with a question is classified and then answered with RAG, "
                "a request starting with *Generate* creates and classifies an image, and any other text "
                "is answered with RAG.")
            with gr.Row():
                with gr.Column(scale=1):
                    s_image = gr.Image(type="pil", label="Image (optional)")
                    s_text = gr.Textbox(label="Text (optional)", lines=2,
                                        placeholder="What does TUM mean?   or   Generate a histology patch for mucus")
                    s_seed = gr.Number(label="Seed (generation)", value=100, precision=0)
                    s_btn = gr.Button("Send", variant="primary")
                with gr.Column(scale=2):
                    s_trace = gr.Markdown()
                    s_pred = gr.Markdown()
                    s_gen = gr.Image(label="Generated image", type="pil", interactive=False, height=250)
                    s_answer = gr.Textbox(label="Answer", lines=5, interactive=False)
                    s_sources = gr.Textbox(label="Sources", lines=3, interactive=False)

        with gr.Tab("Generation evaluation"):
            gr.Markdown(
                "Generate several images for every class and measure how often each classifier returns the "
                "requested class.")
            with gr.Row():
                e_n = gr.Slider(1, 10, value=3, step=1, label="Images per class")
                e_seed = gr.Number(label="First seed", value=0, precision=0)
                e_btn = gr.Button("Run evaluation", variant="primary")
            e_md = gr.Markdown()
            e_table = gr.Dataframe(interactive=False, wrap=True)
            e_gallery = gr.Gallery(label="One sample per class (requested class → ResNet-18 prediction)",
                                   columns=5, height=300)

        with gr.Tab("System status"):
            gr.Markdown(status_md())

    gr.Markdown("### Ask about the image or the tissue class")
    banner = gr.Markdown(_context_banner(None), elem_classes="context-banner")
    with gr.Row():
        with gr.Column(scale=1):
            c_question = gr.Textbox(
                label="Question", lines=3,
                placeholder="e.g. What are the typical features of this tissue? "
                            "Leave empty for an automatic description.")
            c_btn = gr.Button("Ask", variant="primary")
        with gr.Column(scale=2):
            c_answer = gr.Textbox(label="Answer", lines=7, interactive=False)
            c_sources = gr.Textbox(label="Retrieved sources", lines=4, interactive=False)
            with gr.Accordion("Query sent to the RAG (includes the classifier prediction)", open=False):
                c_query = gr.Textbox(show_label=False, lines=3, interactive=False)

    gr.HTML('<div class="app-footer">IG.3513 Advanced Deep Learning, ISEP. '
            "Educational tool, not for medical diagnosis.</div>")

    a_outputs = [a_md, a_ml_p, a_cnn_p, a_res_p, ctx_state, banner]
    a_image.change(run_classification, [a_image, a_ml, ctx_state], a_outputs)
    a_ml.change(run_classification, [a_image, a_ml, ctx_state], a_outputs)
    b_btn.click(run_generation, [b_prompt, b_seed, a_ml, ctx_state],
                [b_used, b_image, b_md, b_res_p, ctx_state, banner])
    c_btn.click(run_question, [c_question, ctx_state], [c_answer, c_sources, c_query])
    s_btn.click(run_assistant, [s_text, s_image, a_ml, s_seed, ctx_state],
                [s_trace, s_pred, s_gen, s_answer, s_sources, ctx_state, banner])
    e_btn.click(evaluate_generation, [e_n, e_seed, a_ml], [e_md, e_table, e_gallery])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, theme=THEME, css=CSS)
