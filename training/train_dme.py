
import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import models, transforms

# ==========================================
# STEP 1: DATASET PATHS
# ==========================================

BASE_DIR = r"C:\projects\Datasets fro Mini\archive (9)"

IMAGE_DIR = os.path.join(BASE_DIR, "OCT", "OCT_NEW")
CSV_PATH = os.path.join(BASE_DIR, "OCT.csv")

print("PyTorch version:", torch.__version__)
print("Image folder exists:", os.path.exists(IMAGE_DIR))
print("CSV exists:", os.path.exists(CSV_PATH))


# ==========================================
# STEP 2: LOAD CSV
# ==========================================

df = pd.read_csv(CSV_PATH)

print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nDME label distribution:")
print(df["DME"].value_counts(dropna=False))

print("\nMissing DME labels:", df["DME"].isna().sum())

print("\nSample records:")
print(df[["Name", "DME"]].head())


# ==========================================
# STEP 3: IDENTIFY FILENAME GROUPS
# ==========================================

def get_group(name):
    name = str(name).lower()

    if name.startswith("dme_train"):
        return "dme_train"
    elif name.startswith("normal_train"):
        return "normal_train"
    elif name.startswith("dme_val"):
        return "dme_val"
    elif name.startswith("normal_val"):
        return "normal_val"
    else:
        return "other"


df["group"] = df["Name"].apply(get_group)

print("\nFilename groups:")
print(df["group"].value_counts())

print("\nDME labels by filename group:")
print(pd.crosstab(df["group"], df["DME"]))


# ==========================================
# STEP 4: MATCH CSV NAMES WITH IMAGE FILES
# ==========================================

# CSV names do not contain .jpg, so add it.

df["image_path"] = df["Name"].apply(
    lambda name: os.path.join(IMAGE_DIR, str(name) + ".jpg")
)

df["image_exists"] = df["image_path"].apply(
    lambda path: os.path.isfile(path)
)

print("\nImages found:", df["image_exists"].sum())
print("Images missing:", (~df["image_exists"]).sum())

print("\nMissing image examples:")
print(df.loc[~df["image_exists"], "Name"].head())


# ==========================================
# STEP 5: SUMMARY
# ==========================================

print("\nDataset verification completed.")

# ==========================================
# STEP 6: CREATE PYTORCH DATASET
# ==========================================

class DMEDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        label = int(row["DME"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ==========================================
# STEP 7: IMAGE TRANSFORMATIONS
# ==========================================

# ==========================================
# STEP 7: IMAGE TRANSFORMATIONS
# ==========================================

# Augmentation for training images
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=5),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# No augmentation for validation images
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================
# STEP 8: TRAIN AND VALIDATION DATA
# ==========================================

train_df = df[
    df["group"].isin(["dme_train", "normal_train"])
].copy()

val_df = df[
    df["group"].isin(["dme_val", "normal_val"])
].copy()

train_dataset = DMEDataset(
    train_df,
    transform=train_transform
)

val_dataset = DMEDataset(
    val_df,
    transform=val_transform
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ==========================================
# STEP 9: CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("\nDataLoaders created successfully!")
# ==========================================
# STEP 10: TEST ONE BATCH
# ==========================================

images, labels = next(iter(train_loader))

print("\nBatch verification:")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Labels:", labels.tolist())
print("Image data type:", images.dtype)

# ==========================================

# ==========================================
# STEP 11: BUILD PRETRAINED MOBILENETV2
# ==========================================

# Load pretrained MobileNetV2
weights = models.MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights)

# Freeze feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace final classification layer
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(input_features, 2)

# Use CPU
device = torch.device("cpu")
model = model.to(device)

print("\nPretrained MobileNetV2 loaded successfully!")
print("Input features:", input_features)
print("Output classes:", model.classifier[1].out_features)
print("Device:", device)

# ==========================================
# STEP 12: LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

print("\nLoss function:", criterion)
print("Optimizer:", optimizer)
print("Learning rate: 0.001")

# ==========================================
# STEP 13: TRAINING LOOP
# ==========================================

NUM_EPOCHS = 1

for epoch in range(NUM_EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")
    print(f"Training Loss: {epoch_loss:.4f}")
    print(f"Training Accuracy: {epoch_accuracy:.2f}%")

print("\nTraining completed!")
# STEP 14: SAVE TRAINED MODEL

torch.save(model.state_dict(), "dme_model.pth")

print("Model saved successfully!")

# STEP 15: VALIDATE THE MODEL

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

validation_accuracy = 100 * correct / total

print("\nValidation Results")
print("Total images:", total)
print("Correct predictions:", correct)
print(f"Validation Accuracy: {validation_accuracy:.2f}%")

# ==========================================
# STEP 16: CONFUSION MATRIX AND METRICS
# ==========================================

from sklearn.metrics import confusion_matrix, classification_report

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_predictions)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=["Normal", "DME"]
))