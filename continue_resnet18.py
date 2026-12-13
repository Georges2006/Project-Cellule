import torch
from torch import nn
from torchvision.models import resnet18
from pathlib import Path
from medmnist import PathMNIST
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
from torch.optim import Adam
from sklearn.metrics import accuracy_score, f1_score

# Load the checkpoint that has already completed one round of fine-tuning.
data_folder = Path(__file__).resolve().parent.parent / "pathmnist-data"
start_checkpoint_path = (
    data_folder.parent / "pathmnist-checkpoints" / "resnet18_layer4_epoch1.pt"
)

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 9)

checkpoint = torch.load(start_checkpoint_path, map_location="cpu", weights_only=True)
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

# Load validation data once and reuse it for all three epochs.
val_data = PathMNIST(
    split="val",
    size=64,
    root=str(data_folder),
    download=False,
    transform=image_transform,
)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# Use the starting checkpoint as the score to beat.
starting_epoch = checkpoint["epoch"]
best_epoch = starting_epoch
best_macro_f1 = float(checkpoint["val_macro_f1"])
best_path = start_checkpoint_path
new_checkpoint_path = start_checkpoint_path.with_name(
    "resnet18_layer4_best_extra3.pt"
)

for epoch in range(starting_epoch + 1, starting_epoch + 4):
    # Update layer4 and the classifier while keeping BatchNorm statistics fixed.
    train_loss_sum = 0.0
    train_samples = 0

    for batch_number, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * images.size(0)
        train_samples += images.size(0)

        if batch_number % 200 == 0:
            print(f"Fine-tuning epoch {epoch} | Batch {batch_number}/{len(train_loader)}")

    # Collect predictions on the full validation set.
    val_targets = []
    val_predictions = []

    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images.to(device))
            val_targets.extend(labels.squeeze(1).tolist())
            val_predictions.extend(logits.argmax(dim=1).cpu().tolist())

    val_accuracy = accuracy_score(val_targets, val_predictions)
    val_macro_f1 = f1_score(
        val_targets,
        val_predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    )

    print(
        f"Fine-tuning epoch {epoch} | "
        f"Train loss: {train_loss_sum / train_samples:.4f} | "
        f"Val accuracy: {val_accuracy:.2%} | Val macro-F1: {val_macro_f1:.2%}"
    )

    # Save a separate checkpoint only when validation macro-F1 improves.
    if val_macro_f1 > best_macro_f1:
        best_epoch = epoch
        best_macro_f1 = float(val_macro_f1)
        best_path = new_checkpoint_path

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": best_epoch,
                "val_macro_f1": best_macro_f1,
                "val_accuracy": float(val_accuracy),
            },
            best_path,
        )
        print(f"Saved new best checkpoint: {best_path}")

print(f"Best fine-tuning epoch: {best_epoch} | Val macro-F1: {best_macro_f1:.2%}")
print("Best checkpoint", best_path)