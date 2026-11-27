"""
Implements and trains the 3-task Detailed Design pipeline for RetinaScreen:
  Task 1 (Quality): EfficientNet-B0 (800->448) + EfficientNet-B0 (500->448) + ML-EfficientNet-B0 (448)
  Task 2 (Referable DR): ResNet-18 (800x800) + EfficientNet-B0 (800x800) + ML-EfficientNet-B0 (800x800),
                         5-fold patient-grouped CV, keeping top 3 of 5 folds by AUROC.
  Task 3 (DME): EfficientNet-B0 + ML-EfficientNet-B0 initialized from Task 2 weights + TTA on ML-EfficientNet-B0.

Note on DME dataset: DeepDRiD UWF contains DR_level only (no DME column), so Task 3 initializes
from Task 2 UWF DR weights and trains on standard color fundus DME labels from archive (9)/EYE FUNDUS.csv.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "fastapi"))

from app.detailed_arch import (  # noqa: E402
    EfficientNetB0Binary,
    MLEfficientNetB0Binary,
    ResNet18Binary,
    build_tta_views,
    preprocess_800,
    preprocess_task1_500_to_448,
    preprocess_task1_800_to_448,
)

DEEPDRID_BASE = Path(r"C:\projects\Datasets fro Mini\DeepDRiD")
ARCHIVE9_BASE = Path(r"C:\projects\Datasets fro Mini\archive (9)")
OUT_DIR = PROJECT_ROOT / "fastapi" / "models" / "detailed"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)


# ---------------- DATA LOADERS ----------------


def load_task1_quality_records(max_reg_train: int = 400, max_reg_val: int = 200):
    """Combines DeepDRiD regular-fundus Overall quality (0/1) with UWF gradable (1) vs low-quality (0)."""
    reg_base = DEEPDRID_BASE / "regular_fundus_images"
    uwf_base = DEEPDRID_BASE / "ultra-widefield_images"

    def read_reg(split: str, limit: int) -> list[tuple[Path, int]]:
        df = pd.read_csv(reg_base / split / f"{split}.csv")
        rows: list[tuple[Path, int]] = []
        for _, r in df.iterrows():
            rel = Path(str(r["image_path"]).lstrip("\\/"))
            img_p = reg_base / split / "Images" / rel.parent.name / rel.name
            if img_p.is_file():
                rows.append((img_p, int(r["Overall quality"])))
        if limit > 0 and len(rows) > limit:
            rng = np.random.default_rng(SEED)
            labels = np.array([lbl for _, lbl in rows])
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=SEED)
            idx, _ = next(splitter.split(np.zeros(len(rows)), labels))
            rows = [rows[i] for i in idx]
        return rows

    def read_uwf_quality(split: str) -> list[tuple[Path, int]]:
        df = pd.read_csv(uwf_base / split / f"{split}.csv")
        rows: list[tuple[Path, int]] = []
        for _, r in df.iterrows():
            rel = Path(str(r["image_path"]))
            img_p = uwf_base / split / "Images" / rel.parent.name / rel.name
            if img_p.is_file():
                is_good = 0 if int(r["DR_level"]) == 5 else 1
                rows.append((img_p, is_good))
        return rows

    train_rows = read_reg("regular-fundus-training", max_reg_train) + read_uwf_quality("ultra-widefield-training")
    val_rows = read_reg("regular-fundus-validation", max_reg_val) + read_uwf_quality("ultra-widefield-validation")
    print(f"[Task 1 Quality] train={len(train_rows)} (good={sum(y for _, y in train_rows)}), val={len(val_rows)} (good={sum(y for _, y in val_rows)})")
    return train_rows, val_rows


def load_task2_uwf_rdr_records():
    """Loads DeepDRiD UWF DR_level -> binary RDR (DR >= 2 -> 1, DR < 2 -> 0), grouped by patient_id."""
    uwf_base = DEEPDRID_BASE / "ultra-widefield_images"
    cv_rows: list[tuple[Path, int, str]] = []

    for split in ("ultra-widefield-training", "ultra-widefield-validation"):
        df = pd.read_csv(uwf_base / split / f"{split}.csv")
        for _, r in df.iterrows():
            dr = int(r["DR_level"])
            if dr not in (0, 1, 2, 3, 4):
                continue
            rel = Path(str(r["image_path"]))
            img_p = uwf_base / split / "Images" / rel.parent.name / rel.name
            if img_p.is_file():
                cv_rows.append((img_p, 1 if dr >= 2 else 0, f"{split}_{r['patient_id']}"))

    # Held-out Online-Challenge3-Evaluation test set
    eval_dir = uwf_base / "Online-Challenge3-Evaluation"
    xlsx_path = eval_dir / "Challenge3_labels.xlsx"
    with zipfile.ZipFile(xlsx_path) as archive:
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in root.findall(f"{ns}si")]
        ws = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        xlsx_rows = []
        for row in ws.findall(f".//{ns}row"):
            vals = []
            for c in row.findall(f"{ns}c"):
                t = c.attrib.get("t")
                v = c.find(f"{ns}v")
                vals.append("" if v is None or v.text is None else (shared[int(v.text)] if t == "s" else v.text))
            xlsx_rows.append(vals)

    lookup = {p.stem: p for p in (eval_dir / "Images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    test_rows: list[tuple[Path, int]] = []
    for image_id, raw_dr in xlsx_rows[1:]:
        dr = int(float(raw_dr))
        if dr not in (0, 1, 2, 3, 4):
            continue
        p = lookup.get(str(image_id))
        if p is not None:
            test_rows.append((p, 1 if dr >= 2 else 0))

    print(f"[Task 2 RDR] cv_total={len(cv_rows)} (RDR={sum(y for _, y, _ in cv_rows)}), eval_test={len(test_rows)} (RDR={sum(y for _, y in test_rows)})")
    return cv_rows, test_rows


def load_task3_dme_records(max_samples: int = 900):
    """Loads ground-truth labeled fundus DME images (0/1) from archive (9)/EYE FUNDUS.csv."""
    df = pd.read_csv(ARCHIVE9_BASE / "EYE FUNDUS.csv")
    df = df[df["DME"].isin(["0", "1", 0, 1])].copy()
    lookup = {p.stem: p for p in (ARCHIVE9_BASE / "eye fundus (2)").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

    rows: list[tuple[Path, int]] = []
    for _, r in df.iterrows():
        p = lookup.get(str(r["Name"]))
        if p is not None:
            rows.append((p, int(r["DME"])))

    if max_samples > 0 and len(rows) > max_samples:
        labels = np.array([y for _, y in rows])
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=SEED)
        idx, _ = next(splitter.split(np.zeros(len(rows)), labels))
        rows = [rows[i] for i in idx]

    labels = np.array([y for _, y in rows])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(splitter.split(np.zeros(len(rows)), labels))
    train_rows = [rows[i] for i in tr_idx]
    val_rows = [rows[i] for i in va_idx]
    print(f"[Task 3 DME (Standard Fundus)] train={len(train_rows)} (DME={sum(y for _, y in train_rows)}), val={len(val_rows)} (DME={sum(y for _, y in val_rows)})")
    return train_rows, val_rows


# ---------------- FEATURE EXTRACTION & HEAD TRAINING ----------------


def extract_feature_matrix(
    model: nn.Module,
    image_paths: list[Path],
    preprocess_fn,
    batch_size: int = 8,
    use_tta: bool = False,
) -> torch.Tensor:
    model.eval()
    feats: list[torch.Tensor] = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    im.draft("RGB", (1024, 1024))
                    tensors.append(preprocess_fn(im.convert("RGB")))
            batch_x = torch.stack(tensors, dim=0).to(DEVICE)

            if use_tta:
                tta_feats = [model.extract_features(view) for view in build_tta_views(batch_x)]
                # Return [N, T, D] so TTA views can be averaged as probabilities at eval time
                feats.append(torch.stack(tta_feats, dim=1).cpu())
            else:
                feats.append(model.extract_features(batch_x).cpu())
    out = torch.cat(feats, dim=0)
    print(f"    Extracted {tuple(out.shape)} in {time.time() - t0:.1f}s")
    return out


def train_linear_head(
    head_module: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int = 35,
    lr: float = 2e-3,
) -> tuple[dict, float, float]:
    head = copy.deepcopy(head_module).to(DEVICE)
    pos_count = max(1.0, float(train_y.sum().item()))
    neg_count = max(1.0, float((1.0 - train_y).sum().item()))
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)

    best_auc = -1.0
    best_acc = 0.0
    best_state = copy.deepcopy(head.state_dict())

    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(train_x))
        for i in range(0, len(train_x), 32):
            idx = perm[i : i + 32]
            bx = train_x[idx].to(DEVICE)
            by = train_y[idx].to(DEVICE)
            optimizer.zero_grad()
            logits = head(bx).squeeze(-1)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(head(val_x.to(DEVICE)).squeeze(-1)).cpu().numpy()
        val_np = val_y.numpy()
        auc = roc_auc_score(val_np, val_probs) if len(np.unique(val_np)) > 1 else 0.5
        acc = accuracy_score(val_np, (val_probs >= 0.5).astype(int))
        if (auc, acc) > (best_auc, best_acc):
            best_auc = float(auc)
            best_acc = float(acc)
            best_state = copy.deepcopy(head.state_dict())

    return best_state, best_auc, best_acc


def eval_head_probs(head_module: nn.Module, state: dict, feat_x: torch.Tensor) -> np.ndarray:
    head = copy.deepcopy(head_module).to(DEVICE)
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        if feat_x.ndim == 3:
            # TTA shape [N, T, D] -> average predicted probabilities across views
            probs_list = [
                torch.sigmoid(head(feat_x[:, t, :].to(DEVICE)).squeeze(-1)).cpu().numpy()
                for t in range(feat_x.shape[1])
            ]
            return np.mean(probs_list, axis=0)
        return torch.sigmoid(head(feat_x.to(DEVICE)).squeeze(-1)).cpu().numpy()


# ---------------- MAIN PIPELINE TRAINING ----------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-reg-quality", type=int, default=400)
    parser.add_argument("--max-dme-samples", type=int, default=900)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"device": str(DEVICE)}

    # ==========================================================
    # TASK 1: QUALITY GATE (3-model ensemble @ 448x448)
    # ==========================================================
    t1_train, t1_val = load_task1_quality_records(args.max_reg_quality, min(200, args.max_reg_quality))
    t1_tr_paths = [p for p, _ in t1_train]
    t1_tr_y = torch.tensor([y for _, y in t1_train], dtype=torch.float32)
    t1_va_paths = [p for p, _ in t1_val]
    t1_va_y = torch.tensor([y for _, y in t1_val], dtype=torch.float32)

    eff_base = EfficientNetB0Binary(pretrained=True).to(DEVICE)
    ml_eff_base = MLEfficientNetB0Binary(pretrained=True).to(DEVICE)

    print("Extracting Task 1 features (448x448)...")
    t1_tr_ml = extract_feature_matrix(ml_eff_base, t1_tr_paths, preprocess_task1_800_to_448)
    t1_va_ml = extract_feature_matrix(ml_eff_base, t1_va_paths, preprocess_task1_800_to_448)
    t1_tr_800 = t1_tr_ml[:, -1280:]
    t1_va_800 = t1_va_ml[:, -1280:]
    t1_tr_500 = extract_feature_matrix(eff_base, t1_tr_paths, preprocess_task1_500_to_448)
    t1_va_500 = extract_feature_matrix(eff_base, t1_va_paths, preprocess_task1_500_to_448)

    s_q800, auc_q800, acc_q800 = train_linear_head(eff_base.backbone.classifier, t1_tr_800, t1_tr_y, t1_va_800, t1_va_y)
    s_q500, auc_q500, acc_q500 = train_linear_head(eff_base.backbone.classifier, t1_tr_500, t1_tr_y, t1_va_500, t1_va_y)
    s_qml, auc_qml, acc_qml = train_linear_head(ml_eff_base.classifier, t1_tr_ml, t1_tr_y, t1_va_ml, t1_va_y)

    p_q_ens = (
        eval_head_probs(eff_base.backbone.classifier, s_q800, t1_va_800)
        + eval_head_probs(eff_base.backbone.classifier, s_q500, t1_va_500)
        + eval_head_probs(ml_eff_base.classifier, s_qml, t1_va_ml)
    ) / 3.0
    q_ens_auc = float(roc_auc_score(t1_va_y.numpy(), p_q_ens))
    q_ens_acc = float(accuracy_score(t1_va_y.numpy(), (p_q_ens >= 0.5).astype(int)))
    print(f"[Task 1 Quality Ensemble] val_acc={q_ens_acc*100:.2f}%, val_AUROC={q_ens_auc:.4f}")

    torch.save(
        {
            "eff_backbone": eff_base.backbone.features.state_dict(),
            "head_eff_800": s_q800,
            "head_eff_500": s_q500,
            "head_ml_eff": s_qml,
        },
        OUT_DIR / "task1_quality.pth",
    )
    summary["task1_quality"] = {"val_accuracy": q_ens_acc, "val_auroc": q_ens_auc}

    # ==========================================================
    # TASK 2: REFERABLE DR (5-fold CV, top 3 by AUROC @ 800x800)
    # ==========================================================
    t2_cv, t2_test = load_task2_uwf_rdr_records()
    t2_cv_paths = [p for p, _, _ in t2_cv]
    t2_cv_y = np.array([y for _, y, _ in t2_cv], dtype=np.float32)
    t2_cv_groups = np.array([g for _, _, g in t2_cv])
    t2_test_paths = [p for p, _ in t2_test]
    t2_test_y = np.array([y for _, y in t2_test], dtype=np.int64)

    res_base = ResNet18Binary(pretrained=True).to(DEVICE)
    print("Extracting Task 2 (800x800) features for ResNet-18, EfficientNet-B0, ML-EfficientNet-B0...")
    f_res_cv = extract_feature_matrix(res_base, t2_cv_paths, preprocess_800)
    f_ml_cv = extract_feature_matrix(ml_eff_base, t2_cv_paths, preprocess_800)
    f_eff_cv = f_ml_cv[:, -1280:]

    f_res_test = extract_feature_matrix(res_base, t2_test_paths, preprocess_800)
    f_ml_test = extract_feature_matrix(ml_eff_base, t2_test_paths, preprocess_800)
    f_eff_test = f_ml_test[:, -1280:]

    sgkf = StratifiedGroupKFold(n_splits=5)
    fold_results = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(t2_cv)), t2_cv_y, t2_cv_groups), start=1):
        tr_y_t = torch.tensor(t2_cv_y[tr_idx], dtype=torch.float32)
        va_y_t = torch.tensor(t2_cv_y[va_idx], dtype=torch.float32)

        s_res, _, _ = train_linear_head(res_base.backbone.fc, f_res_cv[tr_idx], tr_y_t, f_res_cv[va_idx], va_y_t, epochs=45)
        s_eff, _, _ = train_linear_head(eff_base.backbone.classifier, f_eff_cv[tr_idx], tr_y_t, f_eff_cv[va_idx], va_y_t, epochs=45)
        s_ml, _, _ = train_linear_head(ml_eff_base.classifier, f_ml_cv[tr_idx], tr_y_t, f_ml_cv[va_idx], va_y_t, epochs=45)

        p_fold = (
            eval_head_probs(res_base.backbone.fc, s_res, f_res_cv[va_idx])
            + eval_head_probs(eff_base.backbone.classifier, s_eff, f_eff_cv[va_idx])
            + eval_head_probs(ml_eff_base.classifier, s_ml, f_ml_cv[va_idx])
        ) / 3.0
        fold_auc = float(roc_auc_score(t2_cv_y[va_idx], p_fold))
        fold_acc = float(accuracy_score(t2_cv_y[va_idx], (p_fold >= 0.5).astype(int)))
        print(f"  Fold {fold_idx}/5 | val_AUROC={fold_auc:.4f} | val_acc={fold_acc*100:.2f}%")
        fold_results.append(
            {
                "fold": fold_idx,
                "auroc": fold_auc,
                "acc": fold_acc,
                "resnet_head": s_res,
                "eff_head": s_eff,
                "ml_eff_head": s_ml,
            }
        )

    fold_results.sort(key=lambda d: d["auroc"], reverse=True)
    top3_folds = fold_results[:3]
    print("Selected Top 3 folds by AUROC:", [(f["fold"], round(f["auroc"], 4)) for f in top3_folds])

    test_fold_probs = []
    for f in top3_folds:
        p = (
            eval_head_probs(res_base.backbone.fc, f["resnet_head"], f_res_test)
            + eval_head_probs(eff_base.backbone.classifier, f["eff_head"], f_eff_test)
            + eval_head_probs(ml_eff_base.classifier, f["ml_eff_head"], f_ml_test)
        ) / 3.0
        test_fold_probs.append(p)
    t2_test_probs = np.mean(test_fold_probs, axis=0)
    t2_test_preds = (t2_test_probs >= 0.5).astype(int)
    t2_test_auc = float(roc_auc_score(t2_test_y, t2_test_probs))
    t2_test_acc = float(accuracy_score(t2_test_y, t2_test_preds))
    t2_test_f1 = float(f1_score(t2_test_y, t2_test_preds))
    print(f"[Task 2 RDR Top-3 Ensemble on Challenge3] test_acc={t2_test_acc*100:.2f}%, test_AUROC={t2_test_auc:.4f}, test_F1={t2_test_f1:.4f}")
    print(classification_report(t2_test_y, t2_test_preds, target_names=["non-RDR", "RDR"], zero_division=0))

    torch.save(
        {
            "resnet_state": res_base.backbone.state_dict(),
            "eff_features_state": eff_base.backbone.features.state_dict(),
            "top3_folds": top3_folds,
        },
        OUT_DIR / "task2_rdr_ensemble.pth",
    )
    summary["task2_rdr"] = {
        "top3_folds": [{"fold": f["fold"], "val_auroc": f["auroc"]} for f in top3_folds],
        "test_accuracy": t2_test_acc,
        "test_auroc": t2_test_auc,
        "test_f1": t2_test_f1,
    }

    # ==========================================================
    # TASK 3: DME (Initialized from Task 2 weights + TTA on ML-EfficientNet-B0)
    # ==========================================================
    t3_train, t3_val = load_task3_dme_records(args.max_dme_samples)
    t3_tr_paths = [p for p, _ in t3_train]
    t3_tr_y = torch.tensor([y for _, y in t3_train], dtype=torch.float32)
    t3_va_paths = [p for p, _ in t3_val]
    t3_va_y = torch.tensor([y for _, y in t3_val], dtype=torch.float32)

    # Initialize Task 3 models directly from Task 2's best fold weights
    best_t2 = top3_folds[0]
    t3_eff_head = copy.deepcopy(eff_base.backbone.classifier)
    t3_eff_head.load_state_dict(best_t2["eff_head"])
    t3_ml_head = copy.deepcopy(ml_eff_base.classifier)
    t3_ml_head.load_state_dict(best_t2["ml_eff_head"])

    print("Extracting Task 3 (800x800) features (with 4-view TTA on val for ML-EfficientNet-B0)...")
    t3_tr_ml = extract_feature_matrix(ml_eff_base, t3_tr_paths, preprocess_800)
    t3_tr_eff = t3_tr_ml[:, -1280:]
    t3_va_ml_tta = extract_feature_matrix(ml_eff_base, t3_va_paths, preprocess_800, use_tta=True)
    t3_va_eff = t3_va_ml_tta[:, 0, -1280:]

    s_t3_eff, _, _ = train_linear_head(t3_eff_head, t3_tr_eff, t3_tr_y, t3_va_eff, t3_va_y, epochs=45)
    s_t3_ml, _, _ = train_linear_head(t3_ml_head, t3_tr_ml, t3_tr_y, t3_va_ml_tta.mean(dim=1), t3_va_y, epochs=45)

    p_t3_eff = eval_head_probs(t3_eff_head, s_t3_eff, t3_va_eff)
    p_t3_ml_tta = eval_head_probs(t3_ml_head, s_t3_ml, t3_va_ml_tta)
    p_t3_ens = (p_t3_eff + p_t3_ml_tta) / 2.0
    t3_preds = (p_t3_ens >= 0.5).astype(int)
    t3_auc = float(roc_auc_score(t3_va_y.numpy(), p_t3_ens))
    t3_acc = float(accuracy_score(t3_va_y.numpy(), t3_preds))
    t3_f1 = float(f1_score(t3_va_y.numpy(), t3_preds))
    print(f"[Task 3 DME (Task 2 init + TTA)] val_acc={t3_acc*100:.2f}%, val_AUROC={t3_auc:.4f}, val_F1={t3_f1:.4f}")
    print(classification_report(t3_va_y.numpy(), t3_preds, target_names=["No DME", "DME"], zero_division=0))

    torch.save(
        {
            "eff_features_state": eff_base.backbone.features.state_dict(),
            "head_eff": s_t3_eff,
            "head_ml_eff": s_t3_ml,
        },
        OUT_DIR / "task3_dme_ensemble.pth",
    )
    summary["task3_dme"] = {
        "dataset": "archive (9)/EYE FUNDUS.csv (standard color fundus DME; no UWF DME dataset on disk)",
        "val_accuracy": t3_acc,
        "val_auroc": t3_auc,
        "val_f1": t3_f1,
    }

    (OUT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved Detailed Design bundles to:", OUT_DIR)


if __name__ == "__main__":
    main()
