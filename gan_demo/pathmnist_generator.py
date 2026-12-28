"""PathMNIST class-conditioned VAE prototype and SVM inference adapter."""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Resize, ToTensor


LABELS = (
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal colon mucosa", "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
)
LATENT_SIZE = 64
IMAGE_SIZE = 128
CHECKPOINT = Path(__file__).with_name("pathmnist_cvae.pt")


def class_from_prompt(prompt):
    normalized = " ".join(re.findall(r"\w+", prompt.casefold()))
    matches = [
        index for index, label in enumerate(LABELS)
        if f" {' '.join(re.findall(r'\w+', label))} " in f" {normalized} "
    ]
    if len(matches) != 1:
        raise ValueError("Include exactly one PathMNIST class: " + ", ".join(LABELS))
    return matches[0]


class ConditionalVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(),
        )
        self.posterior = nn.Linear(64 * 8 * 8 + len(LABELS), 2 * LATENT_SIZE)
        self.project = nn.Linear(LATENT_SIZE + len(LABELS), 64 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def decode(self, latent, condition):
        projected = self.project(torch.cat((latent, condition), dim=1))
        return self.decoder(projected.reshape(-1, 64, 8, 8))

    def forward(self, image, condition):
        posterior = self.posterior(torch.cat((self.encoder(image), condition), dim=1))
        mean, log_variance = posterior.chunk(2, dim=1)
        log_variance = log_variance.clamp(-12, 8)
        latent = mean + torch.exp(log_variance / 2) * torch.randn_like(mean)
        return self.decode(latent, condition), mean, log_variance


def train(root, checkpoint, epochs, samples_per_class, seed, source_size):
    from medmnist import PathMNIST

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    transform = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE)), ToTensor()])
    data = PathMNIST(split="train", size=source_size, root=str(root),
                    transform=transform, download=True)
    indices = []
    for label in range(len(LABELS)):
        candidates = np.flatnonzero(data.labels.ravel() == label)
        indices.extend(rng.choice(candidates, min(samples_per_class, len(candidates)),
                                  replace=False).tolist())
    loader = DataLoader(Subset(data, indices), batch_size=64, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        total = 0.0
        for image, label in loader:
            image = image.to(device)
            condition = F.one_hot(label.flatten().long(), len(LABELS)).float().to(device)
            generated, mean, log_variance = model(image, condition)
            reconstruction = F.l1_loss(generated, image)
            kl = (-0.5 * (1 + log_variance - mean.square() - log_variance.exp())).mean()
            loss = reconstruction + 0.005 * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * image.size(0)
        print(f"Epoch {epoch + 1}/{epochs} | training loss {total / len(indices):.5f}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "seed": seed, "epochs": epochs,
                "samples_per_class": samples_per_class, "source_size": source_size}, checkpoint)


class ImageGenerator:
    def __init__(self, checkpoint=CHECKPOINT):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = ConditionalVAE()
        self.model.load_state_dict(state["weights"])
        self.model.eval()

    @torch.inference_mode()
    def generate_image(self, prompt, seed=None):
        label = class_from_prompt(prompt)
        condition = F.one_hot(torch.tensor([label]), len(LABELS)).float()
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        latent = torch.randn((1, LATENT_SIZE), generator=rng)
        image = self.model.decode(latent, condition)[0].permute(1, 2, 0)
        pixels = image.mul(255).round().to(torch.uint8).numpy()
        return Image.fromarray(pixels)


def predict_with_svm(image, svm):
    import pandas as pd
    import skimage as ski
    from skimage.feature import graycomatrix, graycoprops
    from scipy.stats import entropy as scipy_entropy

    # Feature function from the team's Extractions_Caractéristiques.py.
    def extract_features(image):

        # Conversion en niveaux de gris
        gray = ski.color.rgb2gray(image)
        gray_uint8 = ski.util.img_as_ubyte(gray)

        # -------------------------------------------------
        # FEATURES DE COULEUR (RGB)
        # -------------------------------------------------

        R = image[:, :, 0]
        G = image[:, :, 1]
        B = image[:, :, 2]

        mean_r, mean_g, mean_b = R.mean(), G.mean(), B.mean()
        std_r, std_g, std_b = R.std(), G.std(), B.std()

        # -------------------------------------------------
        # FEATURES DE TEXTURE (GLCM)
        # -------------------------------------------------

        # Construction de la matrice de cooccurrence
        glcm = graycomatrix(
            gray_uint8,
            distances=[1],
            angles=[0],
            levels=256,
            symmetric=True,
            normed=True
        )

        # Calcul des descripteurs GLCM
        glcm_contrast = graycoprops(glcm, "contrast")[0, 0]
        glcm_homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
        glcm_energy = graycoprops(glcm, "energy")[0, 0]

        # -------------------------------------------------
        # ENTROPIE
        # -------------------------------------------------

        hist, _ = np.histogram(
            gray_uint8,
            bins=256,
            range=(0, 256)
        )

        hist_norm = hist / hist.sum()
        pixel_entropy = scipy_entropy(hist_norm)

        # -------------------------------------------------
        # RETOURNER LES 10 CARACTÉRISTIQUES
        # -------------------------------------------------

        return {
            "Mean_R": mean_r,
            "Mean_G": mean_g,
            "Mean_B": mean_b,
            "Std_R": std_r,
            "Std_G": std_g,
            "Std_B": std_b,
            "GLCM_Contrast": glcm_contrast,
            "GLCM_Homogeneity": glcm_homogeneity,
            "GLCM_Energy": glcm_energy,
            "Entropy": pixel_entropy
        }

    rgb = image.convert("RGB")
    if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
        rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    features = pd.DataFrame([extract_features(np.asarray(rgb))])
    label = int(svm.predict(features)[0])
    return LABELS[label]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--root", type=Path, default=Path("data"))
    training.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    training.add_argument("--epochs", type=int, default=15)
    training.add_argument("--samples-per-class", type=int, default=1000)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--source-size", type=int, choices=(28, 64, 128, 224),
                          default=IMAGE_SIZE)
    generation = commands.add_parser("generate")
    generation.add_argument("prompt")
    generation.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    generation.add_argument("--seed", type=int, default=42)
    generation.add_argument("--output", type=Path, default=Path("generated.png"))
    generation.add_argument("--svm", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if args.epochs < 1 or args.samples_per_class < 1:
            parser.error("epochs and samples-per-class must both be positive")
        train(args.root, args.checkpoint, args.epochs, args.samples_per_class,
              args.seed, args.source_size)
        return
    image = ImageGenerator(args.checkpoint).generate_image(args.prompt, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {args.output}")
    if args.svm:
        import joblib

        print(f"SVM prediction: {predict_with_svm(image, joblib.load(args.svm))}")


if __name__ == "__main__":
    main()

