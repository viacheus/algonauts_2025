"""Banded ridge encoding model (linear readout per band, L2 via Adam weight decay)."""
from __future__ import annotations

import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

BATCH_SIZE = 256
NUM_EPOCHS = 50
PATIENCE = 6
WEIGHT_DECAY = 1e-4  # ridge penalty (Adam weight decay == L2 on the weights)
BASE_LR = 1e-3
DROPOUT = 0.1


class WeightedMSELoss(nn.Module):
    """MSE averaged over bands, each band weighted inversely to its size."""

    def __init__(self, group_sizes: dict):
        super().__init__()
        self.group_sizes = group_sizes
        max_size = max(group_sizes.values())
        w = {g: max_size / s for g, s in group_sizes.items()}
        avg = sum(w.values()) / len(w)
        self.weights = {g: v / avg for g, v in w.items()}

    def forward(self, outputs, targets):
        total, i = 0.0, 0
        for g, size in self.group_sizes.items():
            total = total + F.mse_loss(outputs[:, i:i + size], targets[:, i:i + size]) * self.weights[g]
            i += size
        return total / len(self.group_sizes)


class BandRidgeRegression(nn.Module):
    def __init__(self, input_dim: int, group_sizes: dict, dropout_rate: float = DROPOUT):
        super().__init__()
        self.group_sizes = group_sizes
        self.dropout = nn.Dropout(dropout_rate)
        max_size = max(group_sizes.values())
        self.lr_multipliers = {g: np.sqrt(s / max_size) for g, s in group_sizes.items()}
        self.network_bands = nn.ModuleDict()
        for g, size in group_sizes.items():
            lin = nn.Linear(input_dim, size)
            nn.init.xavier_uniform_(lin.weight, gain=1.0)
            nn.init.zeros_(lin.bias)
            self.network_bands[g] = lin

    def param_groups(self):
        return [{"params": self.network_bands[g].parameters(), "lr": BASE_LR * self.lr_multipliers[g]}
                for g in self.group_sizes]

    def forward(self, x):
        x = self.dropout(x)
        return torch.cat([self.network_bands[g](x) for g in self.group_sizes], dim=1)


def make_bands(n_outputs: int, bands: str, network_labels: np.ndarray | None = None):
    """Return (column order, group_sizes).

    ``chunks50``: consecutive blocks of 50 outputs (original analysis code).
    ``networks17``: one band per Schaefer-17 network (Methods text); columns are
    reordered so that each network is contiguous.
    """
    if bands == "chunks50":
        sizes, remaining, g = {}, n_outputs, 0
        while remaining > 0:
            sizes[f"G{g}"] = min(50, remaining)
            remaining -= sizes[f"G{g}"]
            g += 1
        return np.arange(n_outputs), sizes
    if bands == "networks17":
        assert network_labels is not None and len(network_labels) == n_outputs
        nets = list(dict.fromkeys(network_labels.tolist()))
        order = np.concatenate([np.where(network_labels == n)[0] for n in nets])
        sizes = {n: int(np.sum(network_labels == n)) for n in nets}
        return order, sizes
    raise ValueError(bands)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _predict(model, X, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH_SIZE):
            xb = torch.from_numpy(X[i:i + BATCH_SIZE]).float().to(device)
            out.append(model(xb).cpu().numpy())
    return np.vstack(out)


def fit_predict(X_train, y_train, X_test, y_test, ckpt_dir: str, bands: str = "chunks50",
                network_labels: np.ndarray | None = None, device: str = "cpu", seed: int = 42,
                force: bool = False, predict_train: bool = False) -> dict:
    """Train (or load a cached) BandRidge model and return predictions in raw units.

    As in the original analysis, the held-out season is also used as the
    validation set for early stopping / LR scheduling.
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
    order, group_sizes = make_bands(y_train.shape[1], bands, network_labels)
    inv = np.argsort(order)

    sx = StandardScaler().fit(X_train)
    sy = StandardScaler().fit(y_train[:, order])
    Xtr, Xte = sx.transform(X_train).astype(np.float32), sx.transform(X_test).astype(np.float32)
    ytr = sy.transform(y_train[:, order]).astype(np.float32)
    yte = sy.transform(y_test[:, order]).astype(np.float32)

    set_seed(seed)
    model = BandRidgeRegression(Xtr.shape[1], group_sizes).to(device)
    info = {}
    if os.path.exists(ckpt_path) and not force:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        info = {"best_epoch": ckpt.get("epoch"), "best_val_loss": ckpt.get("val_loss"), "cached": True}
        print(f"  [bandridge] loaded cached checkpoint {ckpt_path}")
    else:
        info = _train(model, Xtr, ytr, Xte, yte, group_sizes, device, ckpt_path)

    out = {"y_pred": sy.inverse_transform(_predict(model, Xte, device))[:, inv], "info": info}
    if predict_train:
        out["y_pred_train"] = sy.inverse_transform(_predict(model, Xtr, device))[:, inv]
    return out


def _train(model, Xtr, ytr, Xva, yva, group_sizes, device, ckpt_path) -> dict:
    train_loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                            batch_size=BATCH_SIZE, shuffle=False)
    criterion = WeightedMSELoss(group_sizes)
    optimizer = torch.optim.Adam(model.param_groups(), weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_loss, best_state, best_epoch, wait, history = float("inf"), None, 0, 0, []
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_loss += criterion(model(xb), yb).item() * xb.size(0)
        va_loss /= len(val_loader.dataset)
        scheduler.step(va_loss)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})

        if va_loss < best_loss:
            best_loss, best_epoch, wait = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"epoch": epoch, "model_state_dict": best_state, "val_loss": best_loss}, ckpt_path)
        else:
            wait += 1
        print(f"  epoch {epoch:02d} train={tr_loss:.4f} val={va_loss:.4f} best={best_loss:.4f}@{best_epoch}")
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    with open(os.path.join(os.path.dirname(ckpt_path), "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    return {"best_epoch": best_epoch, "best_val_loss": best_loss, "cached": False}
