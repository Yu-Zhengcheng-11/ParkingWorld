import torch.nn as nn
import torch
from einops import rearrange


class CustomLayerNorm(nn.Module):
    def __init__(self, normalized_shape, elementwise_affine=False):
        super(CustomLayerNorm, self).__init__()
        self.ln = nn.LayerNorm(normalized_shape, elementwise_affine=elementwise_affine)
        # self.x0, self.x1, self.x2 = normalized_shape
        # self.ln = nn.LayerNorm([self.x1 * self.x2])
        self.dim = len(normalized_shape)

    def forward(self, x):
        if self.dim == 1:
            x_permuted = x.permute(0, 2, 3, 1)
            x_normalized = self.ln(x_permuted)
            # 恢复原始维度顺序
            x_normalized = x_normalized.permute(0, 3, 1, 2)
        else:
            x_normalized = self.ln(x)
        return x_normalized


class ConvBlock(nn.Module):
    def __init__(self, image_size, in_channels, out_channels, kernel_size, stride, padding, use_shortcut=False, layernorm_mode="non_norm_final"):
        super().__init__()
        self.resize_image_size = int(image_size / stride)  # TODO
        self.layernorm_mode = layernorm_mode

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )

        self.norm1 = CustomLayerNorm([out_channels]) if self.layernorm_mode == "norm_final" else CustomLayerNorm(
            [out_channels, self.resize_image_size, self.resize_image_size])

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.norm2 = CustomLayerNorm([out_channels]) if self.layernorm_mode == "norm_final" else CustomLayerNorm(
            [out_channels, self.resize_image_size, self.resize_image_size])

        self.shortcut = nn.Sequential()
        self.norm_short_cut = nn.Sequential()
        if use_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0
                ),
            )
            self.norm_short_cut = CustomLayerNorm(
                [out_channels]) if self.layernorm_mode == "norm_final" else CustomLayerNorm(
                [out_channels, self.resize_image_size, self.resize_image_size])

        # self.act = nn.ReLU()
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        identity = self.shortcut(x)
        identity = self.norm_short_cut(identity)

        # 第一个卷积层
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)

        # 第二个卷积层
        x = self.conv2(x)
        x = self.norm2(x)

        # 残差连接
        x += identity
        x = self.act(x)
        return x


class DeConvBlock(nn.Module):
    def __init__(self, image_size, in_channels, out_channels, kernel_size, stride, padding, output_padding, layernorm_mode="non_norm_final"):
        super().__init__()

        self.layernorm_mode = layernorm_mode

        self.resize_image_size = int(image_size * stride)  # TODO

        self.de_conv = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                          stride=stride, padding=padding, output_padding=output_padding)

        self.norm = CustomLayerNorm([out_channels]) if self.layernorm_mode == "norm_final" else CustomLayerNorm(
            [out_channels, self.resize_image_size, self.resize_image_size])
        # self.act = nn.ReLU(inplace=True)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.de_conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x



class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x):
        return self.fn(self.norm(x))

class Attention(nn.Module):
    def __init__(self, dim, heads=2, dim_head=32, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.qkv(x).chunk(3, dim=-1)  # (q, k, v)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            # nn.Tanh(), # nn.GELU(),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout))
            ]) for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x
