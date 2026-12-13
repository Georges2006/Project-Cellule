import torch
from torch import nn
from torchvision.models import resnet18
from pathlib import Path
from medmnist import PathMNIST
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
from torch.optim import Adam
from sklearn.metrics import accuracy_score, f1_score

# Find the dataset and the checkpoint from classifier-only training.
data_folder = Path(__file__).resolve().parent.parent / "pathmnist-data"
head_checkpoint_path = (
    data_folder.parent / "pathmnist-checkpoints" / "resnet18_head_epoch1.pt"
)

# Rebuild the 9-class model and restore the saved weights.
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 9)

checkpoint = torch.load(head_checkpoint_path, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"Starting validation macro-F1: {checkpoint['val_macro_f1']:.2%}")

# Convert RGB pixels to tensors and normalize each channel.
image_transform = Compose([
    ToTensor(),
    Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

# Load the official 64 x 64 training split.
train_data = PathMNIST(
    split="train",
    size=64,
    root=str(data_folder),
    download=False,
    transform=image_transform,
)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

# Fine-tune the last residual block and the classifier.
model.requires_grad_(False)
model.layer4.requires_grad_(True)
model.fc.requires_grad_(True)

# Move the model to the training device.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("Training device", device)

# Keep the pretrained BatchNorm statistics fixed.
model.eval()

# Use a smaller learning rate for fine-tuning.
criterion = nn.CrossEntropyLoss()
trainable_parameters = [
    *model.layer4.parameters(),
    *model.fc.parameters(),
]
optimizer = Adam(trainable_parameters, lr=0.0001)

train_loss_sum = 0.0
train_samples = 0

for batch_number, (images, labels) in enumerate(train_loader, start=1):
    # Prepare the images and class labels for this batch.
    images = images.to(device)
    labels = labels.squeeze(1).long().to(device)

    # Compute gradients and update the classifier weights.
    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    # Count the loss per image, including the smaller final batch.
    batch_size = images.size(0)
    train_loss_sum += loss.item() * batch_size
    train_samples += batch_size

    if batch_number % 200 == 0:
        print(f"Batch {batch_number}/{len(train_loader)}")

print("Training images processed", train_samples)
print(f"Epoch 1 average training loss: {train_loss_sum / train_samples:.4f}")

# Use the same image preprocessing for the validation split.
val_data = PathMNIST(
    split="val",
    size=64,
    root=str(data_folder),
    download=False,
    transform=image_transform,
)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# Collect one true class and one predicted class per validation image.
model.eval()
val_targets = []
val_predictions = []

with torch.no_grad():
    for images, labels in val_loader:
        logits = model(images.to(device))
        predicted_ids = logits.argmax(dim=1)

        val_targets.extend(labels.squeeze(1).tolist())
        val_predictions.extend(predicted_ids.cpu().tolist())

# Calculate metrics after processing the full validation set.
val_accuracy = accuracy_score(val_targets, val_predictions)
val_macro_f1 = f1_score(
    val_targets,
    val_predictions,
    labels=list(range(9)),
    average="macro",
    zero_division=0,
)

print("Validation images processed", len(val_targets))
print(f"Validation accuracy: {val_accuracy:.2%}")
print(f"Validation macro-F1: {val_macro_f1:.2%}")

# Save the fine-tuned model in a separate checkpoint.
checkpoint_dir = data_folder.parent / "pathmnist-checkpoints"
checkpoint_dir.mkdir(exist_ok=True)
checkpoint_path = checkpoint_dir / "resnet18_layer4_epoch1.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "epoch": 1,
        "val_macro_f1": float(val_macro_f1),
    },
    checkpoint_path,
)
print("Saved checkpoint", checkpoint_path)