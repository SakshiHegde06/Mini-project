"""
Train and evaluate a 5-class MobileNetV2 model on the DeepDRiD Ultra-Widefield (UWF) dataset.
Keeps existing dr_model.pth and dme_model.pth completely untouched and saves to fastapi/models/dr_uwf_model.pth.
"""

import copy
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UWF_BASE = Path(r"C:\projects\Datasets fro Mini\DeepDRiD\ultra-widefield_images")
OUTPUT_MODEL = PROJECT_ROOT / "fastapi" / "models" / "dr_uwf_model.pth"
OUTPUT_PREDS = PROJECT_ROOT / "training" / "uwf_dr_test_predictions.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 12
SEED = 42

# Verified directly from DeepDRiD ultra-widefield-training/Readme.txt
UWF_CLASS_NAMES = [
    "No apparent retinopathy",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "PDR",
]

torch.manual_seed(SEED)
torch.set_num_threads(4)


# ---------------- DATA DISCOVERY ----------------


def load_split_records(split_name: str) -> list[tuple[str, Path, int]]:
    split_dir = UWF_BASE / split_name
    df = pd.read_csv(split_dir / f"{split_name}.csv")
    records: list[tuple[str, Path, int]] = []
    skipped_missing = 0
    skipped_ungradable = 0

    for _, row in df.iterrows():
        label = int(row["DR_level"])
        if label not in (0, 1, 2, 3, 4):
            skipped_ungradable += 1
            continue
        rel = Path(str(row["image_path"]))
        img_path = split_dir / "Images" / rel.parent.name / rel.name
        if not img_path.is_file():
            skipped_missing += 1
            continue
        records.append((str(row["image_id"]), img_path, label))

    print(
        f"[{split_name}] loaded={len(records)}, "
        f"skipped_ungradable={skipped_ungradable}, skipped_missing={skipped_missing}"
    )
    return records


def load_eval_records() -> list[tuple[str, Path, int]]:
    eval_dir = UWF_BASE / "Online-Challenge3-Evaluation"
    xlsx_path = eval_dir / "Challenge3_labels.xlsx"

    with zipfile.ZipFile(xlsx_path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            shared = ["".join(si.itertext()) for si in root.findall(f"{ns}si")]

        ws = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        rows: list[list[str]] = []
        for row in ws.findall(f".//{ns}row"):
            vals: list[str] = []
            for cell in row.findall(f"{ns}c"):
                cell_type = cell.attrib.get("t")
                val_node = cell.find(f"{ns}v")
                if val_node is None or val_node.text is None:
                    vals.append("")
                elif cell_type == "s":
                    vals.append(shared[int(val_node.text)])
                else:
                    vals.append(val_node.text)
            rows.append(vals)

    image_lookup = {
        p.stem: p
        for p in (eval_dir / "Images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    records: list[tuple[str, Path, int]] = []
    skipped_ungradable = 0
    skipped_missing = 0
    for image_id, raw_label in rows[1:]:
        label = int(float(raw_label))
        if label not in (0, 1, 2, 3, 4):
            skipped_ungradable += 1
            continue
        img_path = image_lookup.get(str(image_id))
        if img_path is None:
            skipped_missing += 1
            continue
        records.append((str(image_id), img_path, label))

    print(
        f"[Online-Challenge3-Evaluation] loaded={len(records)}, "
        f"skipped_ungradable={skipped_ungradable}, skipped_missing={skipped_missing}"
    )
    return records


# ---------------- DATASET ----------------


class CachedUWFDataset(Dataset):
    """Pre-resizes high-resolution UWF images to 256x256 RGB in RAM for fast CPU training."""

    def __init__(self, records: list[tuple[str, Path, int]], transform=None):
        self.transform = transform
        self.samples: list[tuple[str, Image.Image, int]] = []
        for image_id, path, label in records:
            with Image.open(path) as img:
                rgb = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            self.samples.append((image_id, rgb, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        _, image, label = self.samples[index]
        if self.transform:
            tensor = self.transform(image)
        else:
            tensor = transforms.ToTensor()(image)
        return tensor, label


# ---------------- TRANSFORMS ----------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def evaluate(model: nn.Module, loader: DataLoader):
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            preds = outputs.argmax(dim=1)
            actual.extend(labels.numpy().tolist())
            predicted.extend(preds.cpu().numpy().tolist())

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
    return accuracy, macro_f1, actual, predicted


def main() -> None:
    print("Device:", DEVICE)
    train_records = load_split_records("ultra-widefield-training")
    val_records = load_split_records("ultra-widefield-validation")
    test_records = load_eval_records()

    train_dataset = CachedUWFDataset(train_records, transform=train_transform)
    val_dataset = CachedUWFDataset(val_records, transform=eval_transform)
    test_dataset = CachedUWFDataset(test_records, transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    counts = [sum(1 for _, _, lbl in train_records if lbl == c) for c in range(5)]
    smoothed = torch.tensor([1.0 / (max(1, c) ** 0.5) for c in counts], dtype=torch.float32)
    class_weights = (smoothed / smoothed.mean()).to(DEVICE)
    print("Train class counts [0..4]:", counts)
    print("Smoothed class weights:", [round(float(w), 3) for w in class_weights])

    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for idx, block in enumerate(model.features):
        requires_grad = idx >= 14
        for param in block.parameters():
            param.requires_grad = requires_grad

    input_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, 5),
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features[14:].parameters(), "lr": 1.5e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_score = (-1.0, -1.0)
    best_state = None
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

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
            preds = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        scheduler.step()
        train_acc = 100.0 * correct / max(1, total)
        val_acc, val_f1, _, _ = evaluate(model, val_loader)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"loss={running_loss / len(train_loader):.4f} | "
            f"train_acc={train_acc:.2f}% | "
            f"val_acc={val_acc * 100:.2f}% | "
            f"val_macro_f1={val_f1:.4f}"
        )

        score = (val_f1, val_acc)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, OUTPUT_MODEL)
            print(f"  -> Saved new best UWF model to {OUTPUT_MODEL}")

    model.load_state_dict(torch.load(OUTPUT_MODEL, map_location=DEVICE, weights_only=True))
    test_acc, test_f1, actual, predicted = evaluate(model, test_loader)

    print("\n========== FINAL DEEPDRID UWF TEST RESULTS ==========")
    print(f"Test accuracy: {test_acc * 100:.2f}%")
    print(f"Test macro F1: {test_f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1, 2, 3, 4],
            target_names=UWF_CLASS_NAMES,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1, 2, 3, 4]))

    pd.DataFrame(
        {
            "image_id": [rec[0] for rec in test_records],
            "actual": actual,
            "predicted": predicted,
        }
    ).to_csv(OUTPUT_PREDS, index=False)
    print(f"\nSaved UWF model: {OUTPUT_MODEL}")
    print(f"Saved test predictions: {OUTPUT_PREDS}")


if __name__ == "__main__":
    main()
