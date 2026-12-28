"""Local conditional GAN for synthetic PathMNIST patches."""
import argparse
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, TensorDataset

from pathmnist_generator import LABELS, class_from_prompt


LATENT_SIZE = 96
CHECKPOINT = Path(__file__).with_name("pathmnist-cgan-64.pt")


class Generator(nn.Module):
    def __init__(self, size=64):
        super().__init__()
        self.class_embedding = nn.Embedding(len(LABELS), 32)
        self.project = nn.Linear(LATENT_SIZE + 32, 128 * 4 * 4)
        blocks = [
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
        ]
        if size == 128:
            blocks.extend([nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
                           nn.BatchNorm2d(16), nn.ReLU()])
        blocks.extend([nn.ConvTranspose2d(16 if size == 128 else 32, 3, 4, 2, 1),
                       nn.Tanh()])
        self.blocks = nn.Sequential(*blocks)

    def forward(self, noise, labels):
        conditioned = torch.cat((noise, self.class_embedding(labels)), dim=1)
        return self.blocks(self.project(conditioned).reshape(-1, 128, 4, 4))


class Discriminator(nn.Module):
    def __init__(self, size=64):
        super().__init__()
        stem = []
        if size == 128:
            stem = [spectral_norm(nn.Conv2d(3, 8, 4, 2, 1)), nn.LeakyReLU(0.2)]
        self.blocks = nn.Sequential(
            *stem,
            spectral_norm(nn.Conv2d(8 if size == 128 else 3, 32, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(32, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(128, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
            nn.Flatten(),
        )
        self.score = spectral_norm(nn.Linear(128 * 4 * 4, 1))
        self.class_embedding = spectral_norm(nn.Embedding(len(LABELS), 128 * 4 * 4))

    def forward(self, images, labels):
        features = self.blocks(images)
        return self.score(features).flatten() + (features * self.class_embedding(labels)).sum(1)


def random_flip(images):
    mask = torch.rand((len(images), 1, 1, 1), device=images.device) < 0.5
    return torch.where(mask, images.flip((3,)), images)


def read_labels(archive, split):
    with ZipFile(archive) as npz, npz.open(f"{split}_labels.npy") as labels:
        return np.lib.format.read_array(labels, allow_pickle=False).ravel()


def read_patches(archive, split, indices):
    """Load selected uint8 patches in index order without expanding the full array."""
    with ZipFile(archive) as npz, npz.open(f"{split}_images.npy") as images:
        if np.lib.format.read_magic(images) != (1, 0):
            raise ValueError("Expected a PathMNIST archive with NPY v1 image arrays")
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(images)
        if fortran_order or dtype != np.uint8 or len(shape) != 4 or shape[-1] != 3:
            raise ValueError("Expected RGB uint8 images in row-major order")
        patch_shape = shape[1:]
        patch_bytes = int(np.prod(patch_shape))
        data_start = images.tell()
        patches = np.empty((len(indices), *patch_shape), dtype=dtype)
        for output_index in np.argsort(indices):
            images.seek(data_start + int(indices[output_index]) * patch_bytes)
            data = images.read(patch_bytes)
            patches[output_index] = np.frombuffer(data, dtype=dtype).reshape(patch_shape)
    return patches


def train(root, checkpoint, epochs, samples_per_class, seed, size):
    torch.manual_seed(seed)
    sample_rng = np.random.default_rng(seed)
    archive = root / f"pathmnist_{size}.npz"
    targets = read_labels(archive, "train")
    indices = []
    for label in range(len(LABELS)):
        candidates = np.flatnonzero(targets == label)
        indices.extend(sample_rng.choice(candidates, min(samples_per_class, len(candidates)),
                                         replace=False).tolist())
    print(f"Reading {len(indices)} native {size}×{size} patches", flush=True)
    patches = torch.from_numpy(read_patches(archive, "train", indices)).permute(0, 3, 1, 2)
    data = TensorDataset(patches, torch.from_numpy(targets[indices]).long())
    loader = DataLoader(data, batch_size=64, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = Generator(size).to(device, memory_format=torch.channels_last)
    discriminator = Discriminator(size).to(device, memory_format=torch.channels_last)
    ema = AveragedModel(generator, multi_avg_fn=get_ema_multi_avg_fn(0.99),
                        use_buffers=True)
    opt_g = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.0, 0.9))

    for epoch in range(1, epochs + 1):
        totals = torch.zeros(2, device=device)
        for images, labels in loader:
            images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            images = images.div_(127.5).sub_(1)
            labels = labels.to(device)
            noise = torch.randn((len(labels), LATENT_SIZE), device=device)
            fake = generator(noise, labels)
            real_scores = discriminator(random_flip(images), labels)
            fake_scores = discriminator(random_flip(fake.detach()), labels)
            discriminator_loss = F.relu(1 - real_scores).mean() + F.relu(1 + fake_scores).mean()
            opt_d.zero_grad(set_to_none=True)
            discriminator_loss.backward()
            opt_d.step()

            discriminator.requires_grad_(False)
            generator_loss = -discriminator(random_flip(fake), labels).mean()
            opt_g.zero_grad(set_to_none=True)
            generator_loss.backward()
            opt_g.step()
            discriminator.requires_grad_(True)
            ema.update_parameters(generator)
            totals += torch.stack((discriminator_loss.detach(), generator_loss.detach()))
        d_loss, g_loss = (totals / len(loader)).tolist()
        print(f"Epoch {epoch}/{epochs} | D {d_loss:.3f} | G {g_loss:.3f}", flush=True)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    weights = deepcopy(ema.module).cpu().state_dict()
    torch.save({"weights": weights, "epochs": epochs, "seed": seed,
                "samples_per_class": samples_per_class, "source_size": size}, checkpoint)


class GANImageGenerator:
    def __init__(self, checkpoint=CHECKPOINT):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.size = state["source_size"]
        self.model = Generator(self.size)
        self.model.load_state_dict(state["weights"])
        self.model.eval()

    @torch.inference_mode()
    def generate_image(self, prompt, seed=None):
        label = class_from_prompt(prompt)
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        noise = torch.randn((1, LATENT_SIZE), generator=rng)
        generated = self.model(noise, torch.tensor([label]))[0]
        pixels = generated.permute(1, 2, 0).add(1).mul(127.5).round().to(torch.uint8).numpy()
        image = Image.fromarray(pixels)
        return image.resize((128, 128), Image.Resampling.BILINEAR) if self.size == 64 else image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples-per-class", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.samples_per_class < 1:
        parser.error("epochs and samples-per-class must both be positive")
    train(args.root, args.checkpoint, args.epochs, args.samples_per_class, args.seed, args.size)


if __name__ == "__main__":
    main()
