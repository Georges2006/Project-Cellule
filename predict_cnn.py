from pathlib import Path
from torchvision.transforms import ToPILImage, ToTensor
import torch
from medmnist import INFO, PathMNIST
from torch import nn
from torchvision.transforms import ToTensor


# Find the saved checkpoint and the existing dataset.
workspace = Path(__file__).resolve().parent.parent
checkpoint_path = Path(__file__).resolve().parent / "pathmnist-checkpoints" / "best_cnn_10epochs.pt"
data_folder = workspace / "pathmnist-data"

# Rebuild the same architecture used during training.
model = nn.Sequential(
    nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(start_dim=1),
    nn.Linear(in_features=32 * 16 * 16, out_features=9),
)

# Load the trained weights onto the CPU and switch to evaluation mode.
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Read one image and its true label from the validation split.
val_data = PathMNIST(
    split="val",
    size=64,
    root=str(data_folder),
    download=False,
    transform=ToTensor(),
)
# Pick one image from the validation set.
sample_index = 0
image, label = val_data[sample_index]

# Add a batch dimension and choose the highest-scoring class.
with torch.no_grad():
    logits = model(image.unsqueeze(0))
    predicted_id = logits.argmax(dim=1).item()

class_names = INFO["pathmnist"]["label"]
print("Loaded epoch", checkpoint["epoch"])
print("Class scores shape", tuple(logits.shape))
print("True class", class_names[str(label.item())])
print("Predicted class", class_names[str(predicted_id)])
print("Validation sample index", sample_index)
preview = ToPILImage()(image)
preview.show()