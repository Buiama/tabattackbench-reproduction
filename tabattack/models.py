"""Model definitions and the training loop for the TabAttackBench reproduction.

Two models are used: logistic regression (LR) and a multilayer perceptron (MLP).
Both follow the authors' PyTorch code. Both return raw scores (logits) for two classes,
which is what the Foolbox attacks expect.

Three model kinds exist:
    "LR"          logistic regression
    "MLP"         a plain MLP that treats every input column (also one-hot columns) as an ordinary number
    "MLP-authors" the authors' MLP, which sends the one-hot columns through embedding tables
                  (see MLPWithEmbeddings). It only differs from "MLP" when there are categorical features
                  (in this project: the Adult dataset).
"""
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Training settings reported in the paper (Section 3.5 and Table 5).
EPOCHS = 20
LEARNING_RATE = 1e-3
HIDDEN_DIMS = (64, 32)
DROPOUT = 0.2

# NOTE: the paper says "batch size 512" for every dataset, but the authors' training notebook
# overrides it for three small datasets. Without these overrides the small datasets get
# only one or two optimisation steps per epoch and the models are badly under-trained.
DEFAULT_BATCH_SIZE = 512
BATCH_SIZES = {"BreastCancer": 64, "WineQuality-Red": 64, "WineQuality-White": 128}


def batch_size_for(dataset_name: str) -> int:
    return BATCH_SIZES.get(dataset_name, DEFAULT_BATCH_SIZE)


def set_seed(seed: int) -> None:
    """Fixes every random number generator that influences training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LogisticRegression(nn.Module):
    """A single linear layer: n_features inputs -> 2 class scores."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 2)

    def forward(self, x):
        return self.linear(x)


class MLP(nn.Module):
    """Two hidden layers (64 and 32 units); each is Linear -> ReLU -> Dropout(0.2)."""

    def __init__(self, n_features: int, hidden_dims=HIDDEN_DIMS, dropout: float = DROPOUT):
        super().__init__()
        self.dropout = dropout
        dims = [n_features] + list(hidden_dims)
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))])
        self.head = nn.Linear(dims[-1], 2)

    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
            x = F.dropout(x, self.dropout, self.training)  # active only in training mode
        return self.head(x)


class MLPWithEmbeddings(nn.Module):
    """The authors' MLP for data with categorical (one-hot) features, reproduced from their code.

    The first n_numerical columns are numerical and are used as they are. Every one-hot column is
    converted with ``.long()`` into an integer index (0 or 1) and looked up in an embedding table
    (8 numbers per column). NOTE: a conversion to integers has no gradient, so the loss does not depend
    smoothly on the one-hot columns and gradient-based attacks see a gradient of exactly zero there.
    """

    def __init__(self, n_numerical: int, categorical_sizes: List[int], embedding_dim: int = 8,
                 hidden_dims=HIDDEN_DIMS, dropout: float = DROPOUT):
        super().__init__()
        self.n_numerical = n_numerical
        self.categorical_sizes = list(categorical_sizes)
        self.dropout = dropout
        # one embedding table per categorical feature, with as many rows as the feature has categories
        self.embeddings = nn.ModuleList([nn.Embedding(k, embedding_dim) for k in self.categorical_sizes])
        input_dim = embedding_dim * sum(self.categorical_sizes) + n_numerical
        dims = [input_dim] + list(hidden_dims)
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))])
        self.head = nn.Linear(dims[-1], 2)

    def forward(self, x):
        x_numerical = x[:, :self.n_numerical]
        x_categorical = x[:, self.n_numerical:].long()  # <- no gradient flows through this conversion
        parts, start = [], 0
        for table, size in zip(self.embeddings, self.categorical_sizes):
            columns = x_categorical[:, start:start + size]
            parts.append(table(columns).view(columns.size(0), -1))
            start += size
        x = torch.cat(parts + [x_numerical], dim=1)
        for layer in self.layers:
            x = F.relu(layer(x))
            x = F.dropout(x, self.dropout, self.training)
        return self.head(x)


def build_model(kind: str, n_features: int, n_numerical: int = None, categorical_sizes: List[int] = None) -> nn.Module:
    if kind == "LR":
        return LogisticRegression(n_features)
    if kind == "MLP":
        return MLP(n_features)
    if kind == "MLP-authors":
        if categorical_sizes:
            return MLPWithEmbeddings(n_numerical, categorical_sizes)
        return MLP(n_features)  # without categorical features it is the same network as "MLP"
    raise ValueError(f"Unknown model '{kind}'. Use 'LR', 'MLP' or 'MLP-authors'.")


def train_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, batch_size: int,
                epochs: int = EPOCHS, lr: float = LEARNING_RATE) -> List[float]:
    """Trains the model in place and returns the average training loss of every epoch.

    NOTE: as in the authors' code, mini-batches are taken in a fixed order (the data were
    shuffled once when splitting; they are not reshuffled every epoch), the optimiser is Adam
    without weight decay, and the model after the last epoch is used (no early stopping).
    """
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for _epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for start in range(0, len(X), batch_size):
            batch_X, batch_y = X[start:start + batch_size], y[start:start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(batch_X), batch_y)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(batch_X)
        history.append(epoch_loss / len(X))
    return history


def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Predicted class (0 or 1) for every row of X. The model is switched to evaluation mode."""
    model.eval()
    with torch.no_grad():
        scores = model(torch.tensor(X, dtype=torch.float32))
    return scores.argmax(dim=1).numpy()


def accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    return float((predict(model, X) == y).mean())
