"""Train and evaluate DH-GAT on SEED 1s DE movingAve using strict LOSO.

Example:
    python src/train_seed1s_loso.py --config configs/seed1s_dhgat_final.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from model_dhgat import DHGAT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracy_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, eps: float = 1e-12) -> float:
    f1_scores = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1_scores.append(2 * precision * recall / (precision + recall + eps))
    return float(np.mean(f1_scores))


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[int(true_label), int(pred_label)] += 1
    return cm


def stratified_train_val_split(
    indices: np.ndarray,
    y: torch.Tensor,
    val_ratio: float,
    num_classes: int,
    seed: int,
    min_val_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=np.int64)
    labels = y[indices].cpu().numpy()

    train_parts, val_parts = [], []
    for cls in range(num_classes):
        cls_indices = indices[labels == cls].copy()
        rng.shuffle(cls_indices)
        n_val = max(min_val_per_class, int(round(len(cls_indices) * val_ratio)))
        n_val = min(n_val, max(1, len(cls_indices) - 1))
        val_parts.append(cls_indices[:n_val])
        train_parts.append(cls_indices[n_val:])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


@torch.no_grad()
def compute_train_stats(x: torch.Tensor, train_idx: np.ndarray, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    x_train = x[train_idx]
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False).clamp_min(eps)
    return mean, std


class FoldDataset(Dataset):
    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        indices: np.ndarray,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        self.x = x
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        x_norm = (self.x[index] - self.mean) / self.std
        return x_norm.float(), self.y[index].long()


def load_cache(cache_path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not os.path.isfile(cache_path):
        raise FileNotFoundError(
            f"Cache not found: {cache_path}\n"
            "Build it first with scripts/build_seed1s_cache.py."
        )
    obj = torch.load(cache_path, map_location="cpu")
    if not {"X", "y", "meta"}.issubset(obj.keys()) or "subj" not in obj["meta"]:
        raise ValueError("Cache must contain keys: X, y, meta['subj'].")
    return obj["X"].float(), obj["y"].long(), obj["meta"]["subj"].long()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> dict:
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0
    total_count = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            preds = logits.argmax(dim=1)

            batch_size = yb.size(0)
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            y_true.append(yb.cpu().numpy())
            y_pred.append(preds.cpu().numpy())

    y_true_np = np.concatenate(y_true)
    y_pred_np = np.concatenate(y_pred)
    return {
        "loss": total_loss / max(1, total_count),
        "accuracy": accuracy_np(y_true_np, y_pred_np),
        "macro_f1": macro_f1_np(y_true_np, y_pred_np, num_classes=num_classes),
        "y_true": y_true_np,
        "y_pred": y_pred_np,
    }


def make_model(in_dim: int, cfg: dict) -> DHGAT:
    return DHGAT(
        in_dim=in_dim,
        num_classes=cfg["num_classes"],
        hidden_dim=cfg["hidden_dim"],
        gat_layers=cfg["gat_layers"],
        gat_heads=cfg["gat_heads"],
        dropout=cfg["dropout"],
        negative_slope=cfg["negative_slope"],
        top_k=cfg["top_k"],
        tau=cfg["similarity_threshold"],
        similarity_metric=cfg["similarity_metric"],
        sim_eps=cfg["sim_eps"],
        symmetrize=cfg["symmetrize"],
        self_loops=cfg["self_loops"],
        rebuild_graph_each_layer=cfg["rebuild_graph_each_layer"],
        attn_mask_fill_value=cfg["attn_mask_fill_value"],
    )


def train_one_fold(
    x: torch.Tensor,
    y: torch.Tensor,
    subj: torch.Tensor,
    test_subject: int,
    seed: int,
    cfg: dict,
    device: torch.device,
) -> dict:
    subjects = subj.cpu().numpy()
    all_indices = np.arange(len(subjects), dtype=np.int64)
    test_idx = all_indices[subjects == test_subject]
    source_idx = all_indices[subjects != test_subject]

    train_idx, val_idx = stratified_train_val_split(
        indices=source_idx,
        y=y,
        val_ratio=cfg["validation_ratio"],
        num_classes=cfg["num_classes"],
        seed=seed + test_subject,
        min_val_per_class=cfg["min_val_per_class"],
    )

    mean, std = compute_train_stats(x, train_idx, eps=cfg["std_eps"])
    train_ds = FoldDataset(x, y, train_idx, mean, std)
    val_ds = FoldDataset(x, y, val_idx, mean, std)
    test_ds = FoldDataset(x, y, test_idx, mean, std)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = make_model(in_dim=x.shape[-1], cfg=cfg).to(device)
    param_count = count_trainable_params(model)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))

    best_state = None
    best_val_f1 = -1.0
    best_epoch = 0
    patience_left = cfg["early_stop_patience"]
    start_time = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if cfg["gradient_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device, cfg["num_classes"])
        val_f1 = val_metrics["macro_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = cfg["early_stop_patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, cfg["num_classes"])

    return {
        "seed": seed,
        "subject": test_subject,
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "params": param_count,
        "train_time_sec": time.time() - start_time,
        "cm": confusion_matrix_np(test_metrics["y_true"], test_metrics["y_pred"], cfg["num_classes"]),
    }


def run_loso(x: torch.Tensor, y: torch.Tensor, subj: torch.Tensor, cfg: dict, device: torch.device) -> list[dict]:
    rows = []
    for seed in cfg["seeds"]:
        set_seed(seed)
        for test_subject in range(1, cfg["num_subjects"] + 1):
            print(f"[seed={seed}] LOSO test subject {test_subject:02d}")
            row = train_one_fold(x, y, subj, test_subject, seed, cfg, device)
            print(
                f"  acc={row['accuracy'] * 100:.2f}% | "
                f"macro_f1={row['macro_f1']:.4f} | best_epoch={row['best_epoch']}"
            )
            rows.append(row)
    return rows


def save_results(rows: list[dict], cfg: dict) -> None:
    save_dir = Path(cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    fold_csv = save_dir / "foldwise_results.csv"
    with fold_csv.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "subject", "accuracy_percent", "macro_f1", "best_epoch", "best_val_f1", "params", "train_time_sec"])
        for row in rows:
            writer.writerow([
                row["seed"],
                row["subject"],
                row["accuracy"] * 100.0,
                row["macro_f1"],
                row["best_epoch"],
                row["best_val_f1"],
                row["params"],
                row["train_time_sec"],
            ])

    seed_summaries = []
    for seed in cfg["seeds"]:
        seed_rows = [row for row in rows if row["seed"] == seed]
        acc = np.array([row["accuracy"] for row in seed_rows])
        f1 = np.array([row["macro_f1"] for row in seed_rows])
        cm = np.sum([row["cm"] for row in seed_rows], axis=0)
        seed_summaries.append({"seed": seed, "accuracy": acc.mean(), "macro_f1": f1.mean(), "cm": cm})

    acc_by_seed = np.array([item["accuracy"] for item in seed_summaries])
    f1_by_seed = np.array([item["macro_f1"] for item in seed_summaries])
    params = rows[0]["params"] if rows else None

    summary_csv = save_dir / "summary.csv"
    with summary_csv.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["accuracy_mean_percent", "accuracy_std_percent", "macro_f1_mean", "macro_f1_std", "params"])
        writer.writerow([
            acc_by_seed.mean() * 100.0,
            acc_by_seed.std(ddof=0) * 100.0,
            f1_by_seed.mean(),
            f1_by_seed.std(ddof=0),
            params,
        ])

    cm_path = save_dir / "confusion_matrices.npz"
    np.savez(cm_path, **{f"seed_{item['seed']}": item["cm"] for item in seed_summaries})

    print("\nFinal summary across seeds")
    print(f"Accuracy: {acc_by_seed.mean() * 100.0:.2f} ± {acc_by_seed.std(ddof=0) * 100.0:.2f}")
    print(f"Macro-F1: {f1_by_seed.mean():.4f} ± {f1_by_seed.std(ddof=0):.4f}")
    print(f"Trainable parameters: {params}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {fold_csv}")
    print(f"Saved: {cm_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DH-GAT with strict LOSO on SEED 1s.")
    parser.add_argument("--config", default="configs/seed1s_dhgat_final.json")
    parser.add_argument("--cache-path", default=None, help="Optional override for cache path.")
    parser.add_argument("--save-dir", default=None, help="Optional override for output directory.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = json.load(file)
    if args.cache_path:
        cfg["cache_path"] = args.cache_path
    if args.save_dir:
        cfg["save_dir"] = args.save_dir

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = resolve_device(cfg.get("device", "auto"))
    x, y, subj = load_cache(cfg["cache_path"])

    if x.ndim != 3 or x.shape[1] != cfg["expected_channels"]:
        raise ValueError(f"Expected X shape (N, {cfg['expected_channels']}, F), got {tuple(x.shape)}")
    if len(torch.unique(subj)) != cfg["num_subjects"]:
        raise ValueError(f"Expected {cfg['num_subjects']} subjects, got {len(torch.unique(subj))}")

    print(f"Cache: {cfg['cache_path']}")
    print(f"Device: {device}")
    print(f"X: {tuple(x.shape)} | y: {tuple(y.shape)} | subjects: {tuple(subj.shape)}")
    print(f"Seeds: {cfg['seeds']}")
    print(f"Model: DH-GAT | top_k={cfg['top_k']} | heads={cfg['gat_heads']}")

    rows = run_loso(x, y, subj, cfg, device)
    save_results(rows, cfg)


if __name__ == "__main__":
    main()
