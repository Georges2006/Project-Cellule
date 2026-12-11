from pathlib import Path
from torchvision.transforms import ToPILImage, ToTensor
import torch
from medmnist import INFO, PathMNIST
from torch import nn
from torchvision.transforms import ToTensor
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader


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

# Use the GPU for batch prediction when CUDA is available.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# Evaluate the selected model on the official test split.
evaluation_split = "test"
evaluation_data = PathMNIST(
    split=evaluation_split,
    size=64,
    root=str(data_folder),
    download=False,
    transform=ToTensor(),
)
evaluation_loader = DataLoader(evaluation_data, batch_size=32, shuffle=False)

# Collect one true label and one prediction per image.
targets = []
predictions = []

with torch.no_grad():
    for images, labels in evaluation_loader:
        logits = model(images.to(device))
        predicted_ids = logits.argmax(dim=1)

        targets.extend(labels.squeeze(1).tolist())
        predictions.extend(predicted_ids.cpu().tolist())

# Compute accuracy and give all 9 classes equal weight in the macro scores.
accuracy = accuracy_score(targets, predictions)
precision, recall, macro_f1, _ = precision_recall_fscore_support(
    targets,
    predictions,
    labels=list(range(9)),
    average="macro",
    zero_division=0,
)

print("Loaded epoch", checkpoint["epoch"])
print("Evaluation split", evaluation_split)
print("Images evaluated", len(targets))
print(f"Accuracy: {accuracy:.2%}")
print(f"Macro-Precision: {precision:.2%}")
print(f"Macro-Recall: {recall:.2%}")
print(f"Macro-F1: {macro_f1:.2%}")