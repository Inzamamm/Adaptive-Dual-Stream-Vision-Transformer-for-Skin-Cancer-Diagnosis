import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, dropout: float, use_cls_token: bool = False) -> None:
        super().__init__()
        self.use_cls_token = use_cls_token
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))

    def forward(self, x: torch.Tensor):
        pooled = x[:, 0] if self.use_cls_token else x.mean(dim=1)
        pooled = self.norm(pooled)
        logits = self.classifier(pooled)
        return logits, pooled
