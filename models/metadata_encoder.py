import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int, depth: int, num_heads: int, dropout: float, mlp_ratio: float) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, embed_dim))
        enc_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=1, dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        x = self.project(metadata).unsqueeze(1)
        x = self.encoder(x)
        return self.norm(x)
