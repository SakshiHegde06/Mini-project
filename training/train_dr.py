
import os
import copy
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ---------------- CONFIGURATION ----------------

BASE = Path(r"C:\projects\Datasets fro Mini\archive (10)")
OUTPUT = Path("dr_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 8

torch.set_num_threads(4)

print("Device:", DEVICE)

# ---------------- DATASET ----------------

class DRDataset(Dataset):

    def __init__(self, csv_file, image_folder, transform=None):
        self.df = pd.read_csv(csv_file)
        self.image_folder = Path(image_folder)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image_id = str(row["id_code"])
        label = int(row["diagnosis"])

        matches = list(self.image_folder.glob(image_id + ".*"))

        if not matches:
            raise FileNotFoundError(f"Image missing: {image_id}")

        image = Image.open(matches[0]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ---------------- TRANSFORMS ----------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- DATA LOADERS ----------------

train_dataset = DRDataset(
    BASE / "train_1.csv",
    BASE / "train_images" / "train_images",
    train_transform
)

val_dataset = DRDataset(
    BASE / "valid.csv",
    BASE / "val_images" / "val_images",
    eval_transform
)

test_dataset = DRDataset(
    BASE / "test.csv",
    BASE / "test_images" / "test_images",
    eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ---------------- CLASS WEIGHTS ----------------

train_df = pd.read_csv(BASE / "train_1.csv")

counts = (
    train_df["diagnosis"]
    .value_counts()
    .sort_index()
    .values
)

class_weights = len(train_df) / (5 * torch.tensor(
    counts, dtype=torch.float32
))

class_weights = class_weights.to(DEVICE)

print("Class counts:", counts)
print("Class weights:", class_weights)

# ---------------- MODEL ----------------

weights = MobileNet_V2_Weights.DEFAULT

model = models.mobilenet_v2(weights=weights)

# Freeze pretrained feature extractor
for param in model.features.parameters():
    param.requires_grad = False

# Replace classifier
input_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(input_features, 5)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=0.001
)

# ---------------- EVALUATION FUNCTION ----------------

def evaluate(loader):
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1, actual, predicted


# ---------------- TRAINING ----------------

best_f1 = -1
best_state = None

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    train_accuracy = 100 * correct / total

    val_accuracy, val_f1, _, _ = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training loss: {running_loss / len(train_loader):.4f}")
    print(f"Training accuracy: {train_accuracy:.2f}%")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Validation macro F1: {val_f1:.4f}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())

        torch.save(best_state, OUTPUT)
        print("Best model saved!")

# ---------------- TEST EVALUATION ----------------

model.load_state_dict(torch.load(
    OUTPUT,
    map_location=DEVICE,
    weights_only=True
))

test_accuracy, test_f1, actual, predicted = evaluate(test_loader)

print("\n========== FINAL TEST RESULTS ==========")
print("Test accuracy:", round(test_accuracy * 100, 2), "%")
print("Test macro F1:", round(test_f1, 4))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=[0, 1, 2, 3, 4],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1, 2, 3, 4]))

# Save predictions
pd.DataFrame({
    "Actual": actual,
    "Predicted": predicted
}).to_csv("dr_test_predictions.csv", index=False)

print("\nModel saved:", OUTPUT)
print("Predictions saved: dr_test_predictions.csv")
