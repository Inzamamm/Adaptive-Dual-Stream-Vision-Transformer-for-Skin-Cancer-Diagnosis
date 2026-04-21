from typing import Dict

import torch
import torch.nn as nn

from models.fusion import DynamicCrossModalFusion
from models.image_transformer import ImageTransformerEncoder
from models.metadata_encoder import MetadataEncoder
from models.prediction_head import PredictionHead


class AdaptiveDualStreamModel(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int, image_depth: int, metadata_depth: int, num_heads: int, mlp_ratio: float, dropout: float, attn_dropout: float, num_classes: int, metadata_input_dim: int, metadata_hidden_dim: int, use_cls_token: bool = False) -> None:
        super().__init__()
        self.image_encoder = ImageTransformerEncoder(image_size, patch_size, in_channels, embed_dim, image_depth, num_heads, mlp_ratio, dropout, attn_dropout, use_cls_token)
        self.metadata_encoder = MetadataEncoder(metadata_input_dim, embed_dim, metadata_hidden_dim, metadata_depth, 1, dropout, mlp_ratio)
        self.fusion = DynamicCrossModalFusion(embed_dim, num_heads, attn_dropout)
        self.head = PredictionHead(embed_dim, num_classes, dropout, use_cls_token)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> Dict[str, torch.Tensor]:
        image_features = self.image_encoder(image)
        metadata_features = self.metadata_encoder(metadata)
        fused = self.fusion(image_features, metadata_features)
        logits, pooled = self.head(fused)
        return {"logits": logits, "pooled_features": pooled, "image_features": image_features, "metadata_features": metadata_features, "fused_features": fused}
