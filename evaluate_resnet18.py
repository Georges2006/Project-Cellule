from pathlib import Path

import torch
from medmnist import PathMNIST
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, ToTensor


# Find the saved checkpoint and the existing dataset.
workspace = Path(__file__).resolve().parent.parent

# Use the saved ResNet-18 checkpoint and the existing dataset.
# Load the shared ResNet-18 checkpoint from inside the repository.
checkpoint_path = Path(__file__).resolve().parent / "pathmnist-checkpoints" / "best_resnet18.pt"
data_folder = workspace / "pathmnist-data"

# Rebuild the 9-class ResNet-18 to load the fine-tuned weights.
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 9)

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

    # Match the preprocessing used during fine-tuning.
    transform=Compose([
        ToTensor(),
        Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]),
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