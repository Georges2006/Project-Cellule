# PathMNIST GAN demo

This local Gradio demo runs the team's 64×64 conditional GAN and saved SVM in sequence using LangChain. The GAN returns an RGB image resized to 128×128 for the existing SVM feature extractor. Gradio displays the original prompt, the generated image, and the predicted label.

## Setup

Use Python 3.12 and Git LFS. Run these commands from the repository root.

```powershell
git lfs install
git lfs pull --include="svm_best.joblib"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r gan_demo/requirements.txt
python gan_demo/pathmnist_demo.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. If PyTorch requires a platform-specific wheel, install the matching `torch` and `torchvision` builds using the [PyTorch installation guide](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

Open [localhost:7860](http://127.0.0.1:7860). The demo loads the included GAN checkpoint and the existing SVM in the repository root. Once the dependencies and weights are present, generation runs locally on CPU without an API key or dataset download.

## Try it

Click **Generate and classify** with the default prompt `Generate a histology patch for smooth muscle` and seed `100`. The tested run returned **smooth muscle**. Another seed may produce a different SVM prediction. Each prompt must contain exactly one of the nine class names listed in the UI.

The SVM matched the intended class in 2 of 10 generated smooth-muscle samples in the fixed evaluation. Use the prediction to demonstrate the integration and discuss generation failures.

## Connect it to the team app

Use `build_workflow(generator, svm)` from `pathmnist_demo.py` to construct the two LangChain steps. Invoke the workflow with `(prompt, seed)` to receive `(prompt, image, prediction)`. Initialize `GANImageGenerator` and load the repository's SVM once at startup.

The checkpoint was trained on 4,608 real patches from the official [PathMNIST](https://medmnist.com/) training split, balanced across nine labels, for 30 epochs with training seed 42. The inference adapter reuses the team's RGB, GLCM, and entropy feature extraction.

## Reproduce the report comparisons

Run these scripts from the repository root with the same Python environment.
Install `medmnist==3.0.2` for the cVAE training and the 64×64 evaluation.
Place the official `pathmnist_64.npz` and `pathmnist_128.npz` archives in `data/`.
The two additional trained checkpoints are included in the team handoff ZIP.
Copy `pathmnist-cvae-64.pt` and `pathmnist-cgan-128.pt` from its `checkpoints/` folder into `gan_demo/`.

- `python gan_demo/evaluate_generator.py` reproduces the cVAE results.
- `python gan_demo/compare_gan.py` compares the cVAE with the 64×64 cGAN.
- `python gan_demo/compare_gan_resolutions.py` compares both cGAN resolutions on smooth muscle.

The scripts write figures and CSV files into `gan_demo/`. Figure rendering uses Segoe UI from the Windows fonts directory.
