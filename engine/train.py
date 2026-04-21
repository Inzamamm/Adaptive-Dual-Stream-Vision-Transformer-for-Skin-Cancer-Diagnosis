from typing import Dict

import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from losses.losses import perturb_metadata


def train_one_epoch(model, dataloader, optimizer, criterion, device, amp: bool = False) -> Dict[str, float]:
    model.train()
    scaler = GradScaler(enabled=amp)
    running = {"loss_total": 0.0, "loss_cls": 0.0, "loss_cons": 0.0}
    n_batches = 0
    for batch in tqdm(dataloader, desc="Training", leave=False):
        images = batch["image"].to(device)
        metadata = batch["metadata"].to(device)
        labels = batch["label"].to(device)
        perturbed_metadata = perturb_metadata(metadata)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp):
            outputs_main = model(images, metadata)
            outputs_perturbed = model(images, perturbed_metadata)
            loss, stats = criterion(outputs_main["logits"], labels, outputs_perturbed["logits"])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        for k in running:
            running[k] += stats[k]
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in running.items()}
