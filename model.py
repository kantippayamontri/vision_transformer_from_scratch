import torch
import torch.nn as nn
import torch.nn.functional as F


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
            stride=patch_size,
        )
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embed_dim)
        )  # special token use for represent all tokens
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1 + num_patches, embed_dim)
        )  # make model know the order of image

    def forward(self, x: torch.Tensor):
        """
        x shape is (B,C,H,W)
        B is batch size
        H is Height
        W is Width
        E is embedding size
        P is Patch size
        N is number of tokens
        """
        B = x.size(0)  # B is batch size
        x = self.proj(x)  # (B,C,H,W) -> (B, E,H/P,W/P)
        x = x.flatten(2).transpose(
            1, 2
        )  # (B,E,H/P,W/P) -> (B,E, H/P + W/P) -> (B,H/P * W/P, E) or (B,N,E)
        cls_token = self.cls_token.expand(B, -1, -1)  # cls token (1,1,E) -> (B,1,E)
        x = torch.cat((cls_token, x), dim=1)  # (B,N,C) -> (B, N + 1, E)
        x = x + self.pos_embed
        return x  # (B, N+1, E)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, drop_rate) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.drop_rate = drop_rate

        self.fc1 = nn.Linear(in_features=in_features, out_features=hidden_features)
        self.fc2 = nn.Linear(in_features=hidden_features, out_features=in_features)

        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        """
        x shape is (B, N+1,E)
        """
        x = self.dropout(
            F.gelu(self.fc1(x))
        )  # (B, N+1, E) -> (B, N+1, hidden_features)
        x = self.dropout(
            self.fc2(x)
        )  # (B, N+1, hidden_features) -> (B, N+1, in_features(E))

        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_dim, drop_rate) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, drop_rate, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, drop_rate)

    def forward(self, x):
        """
        input shape is (B, N+1, E)
        output shape is (B, N+1, E)
        """
        x_norm = self.norm1(x)  # pre-norm (B, N+1, E) -> (B, N+1, E)
        attn_out, _atten_weight = self.attn(
            x_norm, x_norm, x_norm
        )  # (B, N+1, E) -> (B, N+1,E)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransFormer(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        num_classes,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        drop_rate,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.encoder = nn.Sequential(
            *[
                TransformerEncoderLayer(embed_dim, num_heads, mlp_dim, drop_rate)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes) # create a logit

    def forward(self,x):
        x = self.patch_embed(x)
        x = self.encoder(x)
        x = self.norm(x)
        cls_token = x[:, 0]
        
        return self.head(cls_token)
