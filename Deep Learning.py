import torch
from pathlib import Path
from medmnist import INFO, PathMNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from torch import nn
from torch.optim import Adam
from sklearn.metrics import f1_score

project_folder = Path(__file__).resolve().parent
data_folder = project_folder.parent / "pathmnist-data"
data_folder.mkdir(exist_ok=True)

train_data = PathMNIST(
    split="train",
    size=64,
    root=str(data_folder),
    download=True,
    transform=ToTensor(),
)

image, label = train_data[0]
class_id = label.item()
class_name = INFO["pathmnist"]["label"][str(class_id)]

print("Number of training images", len(train_data))
print("Image shape", tuple(image.shape))
print("Image type", image.dtype)
print("Class ID and name", class_id, class_name)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True,
)


## apply a  convolutional neural network to the batch of images and labels.
model = nn.Sequential(
    # First block: RGB images -> 16 feature maps of size 32 x 32.
    nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),

    # Second block: 16 feature maps -> 32 feature maps of size 16 x 16.
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),

    # Flatten each image's features and produce 9 class scores.
    nn.Flatten(start_dim=1),
    nn.Linear(in_features=32 * 16 * 16, out_features=9),
)


# Use the GPU when CUDA is available.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Move the model before creating the optimizer.
model = model.to(device)
print("Training device", device)

# Train all model parameters with one optimizer.
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

# Load the validation data once before the epoch loop.
val_data = PathMNIST(
    split="val",
    size=64,
    root=str(data_folder),
    download=False,
    transform=ToTensor(),
)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

num_epochs = 10

# Store the checkpoint beside the Git repository.
checkpoint_dir = project_folder.parent / "pathmnist-checkpoints"
checkpoint_dir.mkdir(exist_ok=True)
checkpoint_path = checkpoint_dir / "best_cnn_10epochs.pt"

# Start below the minimum possible F1 so the first epoch is always saved.
best_val_macro_f1 = -1.0

for epoch in range(1, num_epochs + 1):
    # Switch back to training mode at the start of every epoch.
    model.train()
    train_loss_sum = 0.0
    train_samples = 0

    for batch_number, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)

        # Compute gradients and update the model weights.
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Accumulate loss per image so the smaller final batch is weighted correctly.
        batch_size = images.size(0)
        batch_loss = loss.item()
        train_loss_sum += batch_loss * batch_size
        train_samples += batch_size

        if batch_number % 200 == 0:
            print(f"Epoch {epoch}/{num_epochs} | Batch {batch_number}/{len(train_loader)}")

    # Evaluate this epoch's model without computing gradients.
    model.eval()
    val_loss_sum = 0.0
    correct_predictions = 0
    val_samples = 0

    # Start with empty lists for this epoch's validation results.
    val_targets = []
    val_predictions = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)

            # Collect true and predicted class IDs from this batch.
            val_targets.extend(labels.cpu().tolist())
            val_predictions.extend(predictions.cpu().tolist())

            batch_size = images.size(0)
            val_loss_sum += loss.item() * batch_size
            correct_predictions += (predictions == labels).sum().item()
            val_samples += batch_size

    # Compute the macro-F1 score for the validation set.
    val_macro_f1 = f1_score(
        val_targets,
        val_predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    )
    print(f"Epoch {epoch}/{num_epochs} | Val macro-F1: {val_macro_f1:.2%}")

    # Save the model only when validation macro-F1 improves.
    if val_macro_f1 > best_val_macro_f1:
        best_val_macro_f1 = val_macro_f1

        # Save the weights and the validation result that selected them.
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": float(val_macro_f1),
            },
            checkpoint_path,
        )

        print(f"Saved best CNN | Epoch {epoch} | Macro-F1 {best_val_macro_f1:.2%}")

    # Print one summary so you can compare epochs.
    print(
        f"Epoch {epoch}/{num_epochs} | "
        f"Train loss: {train_loss_sum / train_samples:.4f} | "
        f"Val loss: {val_loss_sum / val_samples:.4f} | "
        f"Val accuracy: {correct_predictions / val_samples:.2%}"
    )

