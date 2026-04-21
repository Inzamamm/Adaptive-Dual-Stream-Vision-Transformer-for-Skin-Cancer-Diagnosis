from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def save_confusion_matrix_plot(cm: np.ndarray, class_names: List[str], output_path: str, title: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_tsne_plot(features: np.ndarray, labels: np.ndarray, class_names: List[str], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    emb = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(features)
    plt.figure(figsize=(8, 6))
    for idx, name in enumerate(class_names):
        mask = labels == idx
        plt.scatter(emb[mask, 0], emb[mask, 1], s=15, label=name, alpha=0.8)
    plt.legend(fontsize=8, loc="best")
    plt.title("t-SNE Feature Visualization")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_pca_plot(features: np.ndarray, labels: np.ndarray, class_names: List[str], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    emb = PCA(n_components=2).fit_transform(features)
    plt.figure(figsize=(8, 6))
    for idx, name in enumerate(class_names):
        mask = labels == idx
        plt.scatter(emb[mask, 0], emb[mask, 1], s=15, label=name, alpha=0.8)
    plt.legend(fontsize=8, loc="best")
    plt.title("PCA Feature Visualization")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
