from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import compute_classification_metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device, average: str, num_classes: int) -> Tuple[Dict[str, float], Dict]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[np.ndarray] = []
    loss_total = 0.0
    n_batches = 0
    for batch in tqdm(dataloader, desc="Validation", leave=False):
        images = batch["image"].to(device)
        metadata = batch["metadata"].to(device)
        labels = batch["label"].to(device)
        outputs = model(images, metadata)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy())
        loss_total += float(torch.nn.functional.cross_entropy(logits, labels).item())
        n_batches += 1
    metrics = compute_classification_metrics(y_true, y_pred, np.asarray(y_prob), average, num_classes)
    metrics["val_loss"] = loss_total / max(n_batches, 1)
    return metrics, {"y_true": y_true, "y_pred": y_pred, "y_prob": np.asarray(y_prob)}
