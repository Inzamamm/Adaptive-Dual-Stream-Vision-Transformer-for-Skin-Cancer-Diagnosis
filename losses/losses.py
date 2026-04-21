from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationConsistencyLoss(nn.Module):
    def __init__(self, lambda_consistency: float = 0.5) -> None:
        super().__init__()
        self.lambda_consistency = lambda_consistency
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits_main: torch.Tensor, labels: torch.Tensor, logits_perturbed: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cls = self.ce(logits_main, labels)
        prob_main = F.softmax(logits_main, dim=-1)
        prob_perturbed = F.softmax(logits_perturbed, dim=-1)
        loss_cons = F.mse_loss(prob_main, prob_perturbed)
        total_loss = loss_cls + self.lambda_consistency * loss_cons
        return total_loss, {"loss_cls": float(loss_cls.detach().item()), "loss_cons": float(loss_cons.detach().item()), "loss_total": float(total_loss.detach().item())}


def perturb_metadata(metadata: torch.Tensor, noise_std: float = 0.05, mask_prob: float = 0.1) -> torch.Tensor:
    noisy = metadata.clone()
    if noisy.numel() == 0:
        return noisy
    noisy = noisy + torch.randn_like(noisy) * noise_std
    if mask_prob > 0:
        mask = torch.rand_like(noisy) < mask_prob
        noisy = noisy.masked_fill(mask, 0.0)
    return noisy
