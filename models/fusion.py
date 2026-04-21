import torch
import torch.nn as nn


class DynamicCrossModalFusion(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, image_features: torch.Tensor, metadata_features: torch.Tensor) -> torch.Tensor:
        attended, _ = self.cross_attn(query=image_features, key=metadata_features, value=metadata_features)
        gate_input = torch.cat([image_features, attended.expand_as(image_features)], dim=-1)
        alpha = self.gate(gate_input)
        fused = alpha * image_features + (1.0 - alpha) * attended.expand_as(image_features)
        return self.norm(fused)
