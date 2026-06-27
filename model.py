import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        embed_dim,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1,1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1,1 + num_patches), embed_dim)
    
    def forward(self, x):
        ...
