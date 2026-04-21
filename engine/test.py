from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import compute_classification_metrics, compute_classwise_accuracy, get_confusion_matrix


@torch.no_grad()
def test_model(model, dataloader, device, class_names: List[str], average: str = "macro") -> Dict:
    model.eval()
    y_true, y_pred, y_prob, features = [], [], [], []
    for batch in tqdm(dataloader, desc="Testing", leave=False):
        images = batch["image"].to(device)
        metadata = batch["metadata"].to(device)
        labels = batch["label"].to(device)
        outputs = model(images, metadata)
        probs = torch.softmax(outputs["logits"], dim=-1)
        preds = torch.argmax(probs, dim=-1)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy())
        features.extend(outputs["pooled_features"].cpu().numpy())
    y_prob_np = np.asarray(y_prob)
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)
    features_np = np.asarray(features)
    metrics = compute_classification_metrics(y_true_np.tolist(), y_pred_np.tolist(), y_prob_np, average, len(class_names))
    return {
        "metrics": metrics,
        "classwise_accuracy": compute_classwise_accuracy(y_true_np.tolist(), y_pred_np.tolist(), class_names),
        "confusion_matrix": get_confusion_matrix(y_true_np.tolist(), y_pred_np.tolist(), len(class_names)),
        "y_true": y_true_np,
        "y_pred": y_pred_np,
        "y_prob": y_prob_np,
        "features": features_np,
    }
