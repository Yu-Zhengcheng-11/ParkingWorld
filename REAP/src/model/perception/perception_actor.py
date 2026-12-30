import torch.nn as nn

import torch

from bev_pool import bev_pool
from src.config.configs import AgentConfig

from src.model.utils.basic_model import ConvBlock, DeConvBlock

from src.config.config_utils import BEVConfig

import torch.nn.functional as F

import numpy as np

class BevEncoder(nn.Module):
    def __init__(self, use_dropout):
        super().__init__()
        self.network = nn.Sequential(
            # 第一个下采样阶段 [400x400 -> 200x200]
            ConvBlock(400, 64, 128, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            # 第二个下采样阶段 [200x200 -> 100x100]
            ConvBlock(200, 128, 256, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            # 第三个下采样阶段 [100x100 -> 50x50]
            ConvBlock(100, 256, 512, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            # 第四个下采样阶段 [50x50 -> 25x25]
            ConvBlock(50, 512, 1024, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            # nn.Conv2d(1024, 1024, kernel_size=1),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


    def forward(self, x,  flatten=False):
        return self.network(x)



class OCCHead(nn.Module):
    def __init__(self, use_dropout):
        super(OCCHead, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            # ADD
            nn.Flatten(),
            nn.Linear(256 * 25 * 25, 128),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


        self.decoder = nn.Sequential(
            # ADD
            nn.Linear(128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            # 第一层：上采样到 [batch, 64, 50, 50]
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),


            # 第二层：上采样到 [batch, 32, 100, 100]
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),

            # 第三层：上采样到 [batch, 16, 200, 200]
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 2 并应用 Sigmoid 激活函数
            # nn.Conv2d(2, 2, kernel_size=1),
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()

            # nn.Dropout(0.2) if use_dropout else nn.Identity(),

            # nn.Sigmoid()

        )

    def forward(self, bev_features):
        feature_encoder = self.encoder(bev_features)
        output = self.decoder(feature_encoder)
        return feature_encoder.unsqueeze(1), output



class PSDHead(nn.Module):
    def __init__(self, use_dropout):
        super(PSDHead, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            # ADD
            nn.Flatten(),
            nn.Linear(256 * 25 * 25, 128),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.decoder = nn.Sequential(
            # ADD
            nn.Linear(128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            # 第一层：上采样到 [batch, 64, 50, 50]
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),

            # 第二层：上采样到 [batch, 32, 100, 100]
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),

            # 第三层：上采样到 [batch, 16, 200, 200]
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 1 并应用 Sigmoid 激活函数
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )


    def forward(self, bev_features):
        feature_encoder = self.encoder(bev_features)
        output = self.decoder(feature_encoder)
        return feature_encoder.unsqueeze(1), output



class BEVFeature(nn.Module):
    # 分类方案
    def __init__(self, use_dropout):
        super(BEVFeature, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            # ADD
            nn.Flatten(),
            nn.Linear(256 * 25 * 25, 128),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

    def forward(self, bev_features):
        return self.encoder(bev_features).unsqueeze(1)


class OCCHead2D(nn.Module):
    def __init__(self, use_dropout):
        super(OCCHead2D, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 256, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


        self.decoder = nn.Sequential(
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 2 并应用 Sigmoid 激活函数
            # nn.Conv2d(2, 2, kernel_size=1),
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, bev_features):
        feature_encoder = self.encoder(bev_features)
        output = self.decoder(feature_encoder)
        return feature_encoder, output



class PSDHead2D(nn.Module):
    def __init__(self, use_dropout):
        super(PSDHead2D, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 256, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.decoder = nn.Sequential(
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 1 并应用 Sigmoid 激活函数
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )


    def forward(self, bev_features):
        feature_encoder = self.encoder(bev_features)
        output = self.decoder(feature_encoder)
        return feature_encoder, output



class BEVFeature2D(nn.Module):
    # 分类方案
    def __init__(self, use_dropout):
        super(BEVFeature2D, self).__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, 1024, 512, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 256, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

    def forward(self, bev_features):
        return self.encoder(bev_features)



# class BevEncoder(nn.Module):
#     def __init__(self, use_dropout):
#         super().__init__()
#         # 下采样阶段
#         self.stage1 = ConvBlock(400, 64, 128, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 400 -> 200
#         self.stage2 = ConvBlock(200, 128, 256, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 200 -> 100
#         self.stage3 = ConvBlock(100, 256, 512, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 100 -> 50
#         self.stage4 = ConvBlock(50, 512, 1024, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 50 -> 25
#
#         # 横向融合层（FPN风格）
#         self.latlayer1 = nn.Conv2d(512, 1024, kernel_size=1)
#         self.latlayer2 = nn.Conv2d(256, 1024, kernel_size=1)
#         self.latlayer3 = nn.Conv2d(128, 1024, kernel_size=1)
#
#         self.out_conv = nn.Sequential(
#             nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.2) if use_dropout else nn.Identity(),
#         )
#
#     def forward(self, x, flatten=False):
#         # 主干特征提取
#         c1 = self.stage1(x)  # 200x200
#         c2 = self.stage2(c1)  # 100x100
#         c3 = self.stage3(c2)  # 50x50
#         c4 = self.stage4(c3)  # 25x25
#
#         # FPN-style 上采样与融合
#         p4 = c4  # [B, 1024, 25, 25]
#         p3 = self._upsample_add(p4, self.latlayer1(c3))  # [B, 1024, 50, 50]
#         p2 = self._upsample_add(p3, self.latlayer2(c2))  # [B, 1024, 100, 100]
#         p1 = self._upsample_add(p2, self.latlayer3(c1))  # [B, 1024, 200, 200]
#
#         # 最后统一输出到与原结构相同的分辨率：25x25
#         out = F.interpolate(p1, size=c4.shape[-2:], mode="bilinear", align_corners=False)  # 回到 25x25
#         out = self.out_conv(out)
#
#         return out
#
#     def _upsample_add(self, x, y):
#         """上采样并加和"""
#         _, _, H, W = y.shape
#         return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False) + y

class UNetBevEncoder(nn.Module):
    def __init__(self, use_dropout):
        super().__init__()


        self.encoder1 = ConvBlock(400, 64, 128, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 400 -> 200
        self.encoder2 = ConvBlock(200, 128, 256, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 200 -> 100
        self.encoder3 = ConvBlock(100, 256, 512, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 100 -> 50
        self.encoder4 = ConvBlock(50, 512, 1024, kernel_size=3, stride=2, padding=1, use_shortcut=True)  # 50 -> 25

        self.upsample4 = DeConvBlock(image_size=25, in_channels=1024, out_channels=512, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.decoder4 = ConvBlock(image_size=50, in_channels=1024, out_channels=512, kernel_size=3, stride=1, padding=1, use_shortcut=True)

        self.upsample3 = DeConvBlock(image_size=50, in_channels=512, out_channels=256, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.decoder3 = ConvBlock(100, 512, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True)

        self.upsample2 = DeConvBlock(image_size=100, in_channels=256, out_channels=128, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.decoder2 = ConvBlock(200, 256, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True)

        self.upsample1 = DeConvBlock(image_size=200, in_channels=128, out_channels=64, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.decoder1 = ConvBlock(400, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True)

        # self.final_conv = nn.Conv2d(64, 1024, kernel_size=1)  # 输出主 BEV 特征，可用于融合等后续模块

    def forward(self, x, flatten=False):
        # 编码器阶段
        e1 = self.encoder1(x)  # [B, 128, 200, 200]
        e2 = self.encoder2(e1) # [B, 256, 100, 100]
        e3 = self.encoder3(e2) # [B, 512, 50, 50]
        e4 = self.encoder4(e3) # [B, 1024, 25, 25]

        # 解码器阶段 + 跳跃连接
        d4 = torch.cat([self.upsample4(e4), e3], dim=1) # [B, 1024, 50, 50]
        d4 = self.decoder4(d4) # [B, 512, 50, 50]

        d3 = torch.cat([self.upsample3(d4), e2], dim=1) # [B, 512, 100, 100]
        d3 = self.decoder3(d3) # [B, 256, 100, 100]

        d2 = torch.cat([self.upsample2(d3), e1], dim=1) # [B, 256, 200, 200]
        d2 = self.decoder2(d2) # [B, 128, 200, 200]

        d1 = torch.cat([self.upsample1(d2), x], dim=1) # [B, 128, 400, 400]
        d1 = self.decoder1(d1) # [B, 64, 400, 400]

        # out = self.final_conv(d1)      # [B, 1024, 400, 400]
        return d1


class UNetOCCHead(nn.Module):
    # 分类方案
    def __init__(self, use_dropout):
        super(UNetOCCHead, self).__init__()

        self.decoder = nn.Sequential(
            ConvBlock(400, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 32, 16, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 16, 8, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 8, 4, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 4, 2, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()

            # nn.Dropout(0.2) if use_dropout else nn.Identity(),

            # nn.Sigmoid()

        )

    def forward(self, bev_features):
        output = self.decoder(bev_features)
        return None, output

class UNetPSDHead(nn.Module):
    # 分类方案
    def __init__(self, use_dropout):
        super(UNetPSDHead, self).__init__()

        self.decoder = nn.Sequential(
            ConvBlock(400, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 32, 16, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 16, 8, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 8, 4, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(400, 4, 2, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, bev_features):
        output = self.decoder(bev_features)
        return None, output


# class NearFieldBevEncoder(nn.Module):
#     def __init__(self, use_dropout):
#         super().__init__()
#
#         self.network = nn.Sequential(
#             ConvBlock(800, 64, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
#             ConvBlock(400, 64, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
#             ConvBlock(200, 64, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
#             ConvBlock(100, 64, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
#             ConvBlock(50, 64, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
#             nn.Conv2d(64, 128, kernel_size=1),
#             nn.Dropout(0.2) if use_dropout else nn.Identity(),
#         )
#
#     def forward(self, x):
#         return self.network(x)

#
# class NearFieldOCCHead(nn.Module):
#     def __init__(self, use_dropout):
#         super(NearFieldOCCHead, self).__init__()
#
#         self.encoder = nn.Sequential(
#             ConvBlock(25, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
#             ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
#
#             nn.Flatten(),
#             nn.Linear(32 * 25 * 25, 128),
#             nn.Dropout(0.2) if use_dropout else nn.Identity(),
#         )
#
#         self.decoder = nn.Sequential(
#             nn.Linear(128, 32 * 25 * 25),
#             nn.Unflatten(1, (32, 25, 25)),
#
#             # 第一层：上采样到 [batch, 64, 50, 50]
#             DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
#                         output_padding=1),
#             # 第二层：上采样到 [batch, 32, 100, 100]
#             DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
#                         output_padding=1),
#             # 第三层：上采样到 [batch, 16, 200, 200]
#             DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
#                         output_padding=1),
#             DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
#                         output_padding=1),
#             DeConvBlock(image_size=400, in_channels=2, out_channels=2, kernel_size=5, stride=2, padding=2,
#                         output_padding=1),
#             nn.Conv2d(2, 3, kernel_size=1),
#         )
#
#         # self.trig_net = nn.Sequential(
#         #     nn.Linear(128, 32),
#         #     nn.Linear(32, 1),
#         # ).cuda()
#
#
#     def forward(self, bev_features):
#         feature_encoder = self.encoder(bev_features)
#         output = self.decoder(feature_encoder)
#
#
#         return feature_encoder, output



class OCCHeadAttention(nn.Module):
    def __init__(self, num_queries=8, query_dim=128, bev_dim=1024, bev_hw=25, use_dropout=True):
        super(OCCHeadAttention, self).__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.bev_hw = bev_hw

        # Learnable query vectors
        self.queries = nn.Parameter(torch.randn(num_queries, query_dim))

        # BEV channel projection to match query dimension
        self.bev_proj = nn.Linear(bev_dim, query_dim)

        self.pos_encoding = nn.Parameter(torch.randn(bev_hw * bev_hw, query_dim))

        # Use multi-head attention for cross-attention
        self.attn = nn.MultiheadAttention(embed_dim=query_dim, num_heads=4, batch_first=True)

        # Encoder：从 query features 到统一维度
        self.encoder = nn.Sequential(
            nn.Linear(query_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        # Decoder：从 query features 恢复出空间特征图
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_queries * 128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            # 第一层：上采样到 [batch, 64, 50, 50]
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),


            # 第二层：上采样到 [batch, 32, 100, 100]
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),

            # 第三层：上采样到 [batch, 16, 200, 200]
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 2 并应用 Sigmoid 激活函数
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
            nn.Sigmoid()
        )

    def forward(self, bev_feat):
        """
        bev_feat: [B, 1024, 25, 25]
        return: encoded_query_feats [B, N, 128], decoded_outputs [B, N, 2, H, W]
        """
        B, C, H, W = bev_feat.shape
        assert H == self.bev_hw and W == self.bev_hw

        # [B, 625, 1024] → [B, 625, query_dim]
        bev_feat_flat = bev_feat.view(B, C, -1).transpose(1, 2)  # [B, 625, C]
        bev_feat_proj = self.bev_proj(bev_feat_flat) + self.pos_encoding.unsqueeze(0)   # [B, 625, query_dim]

        # Expand queries: [B, num_queries, query_dim]
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Cross-attention
        attn_output, _ = self.attn(queries, bev_feat_proj, bev_feat_proj)  # [B, N, query_dim]

        # Encode each query feature
        encoded_queries = self.encoder(attn_output)  # [B, N, 128]

        # # Decode: loop over N queries
        # decoded_outputs = []
        # for i in range(self.num_queries):
        #     decoded_outputs.append(decoded.unsqueeze(1))      # [B, 1, 2, H, W]
        # decoded_outputs = torch.cat(decoded_outputs, dim=1)    # [B, N, 2, H, W]


        decoded = self.decoder(encoded_queries)  # [B, 1, H, W]
        return encoded_queries, decoded




class BEVFeaureAttention(nn.Module):
    def __init__(self, num_queries=8, query_dim=128, bev_dim=1024, bev_hw=25, use_dropout=True):
        super(BEVFeaureAttention, self).__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.bev_hw = bev_hw

        # Learnable query vectors
        self.queries = nn.Parameter(torch.randn(num_queries, query_dim))

        # BEV channel projection to match query dimension
        self.bev_proj = nn.Linear(bev_dim, query_dim)

        self.pos_encoding = nn.Parameter(torch.randn(bev_hw * bev_hw, query_dim))

        # Use multi-head attention for cross-attention
        self.attn = nn.MultiheadAttention(embed_dim=query_dim, num_heads=4, batch_first=True)

        # Encoder：从 query features 到统一维度
        self.encoder = nn.Sequential(
            nn.Linear(query_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


    def forward(self, bev_feat):
        """
        bev_feat: [B, 1024, 25, 25]
        return: encoded_query_feats [B, N, 128], decoded_outputs [B, N, 2, H, W]
        """
        B, C, H, W = bev_feat.shape
        assert H == self.bev_hw and W == self.bev_hw

        # [B, 625, 1024] → [B, 625, query_dim]
        bev_feat_flat = bev_feat.view(B, C, -1).transpose(1, 2)  # [B, 625, C]
        bev_feat_proj = self.bev_proj(bev_feat_flat) + self.pos_encoding.unsqueeze(0)   # [B, 625, query_dim]

        # Expand queries: [B, num_queries, query_dim]
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Cross-attention
        attn_output, _ = self.attn(queries, bev_feat_proj, bev_feat_proj)  # [B, N, query_dim]

        # Encode each query feature
        encoded_queries = self.encoder(attn_output)  # [B, N, 128]

        return encoded_queries





# class FreeSpace(nn.Module):
#     # 分类方案
#     def __init__(self, use_dropout):
#         super(FreeSpace, self).__init__()
#
#         self.net = nn.Sequential(
#             nn.Linear(128, 256),
#             nn.LeakyReLU(0.2),
#             nn.Linear(256, 512),
#             nn.LeakyReLU(0.2),
#             nn.Linear(512, 1024),
#             nn.LeakyReLU(0.2),
#             nn.Linear(1024, 120), # TODO
#             nn.Sigmoid(),
#             nn.Dropout(0.2) if use_dropout else nn.Identity(),
#         )
#
#     def forward(self, bev_features):
#         return self.net(bev_features)



class PSDHeadAttention(nn.Module):
    def __init__(self, num_queries=8, query_dim=128, bev_dim=1024, bev_hw=25, use_dropout=True):
        super(PSDHeadAttention, self).__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.bev_hw = bev_hw

        # Learnable query vectors
        self.queries = nn.Parameter(torch.randn(num_queries, query_dim))

        # BEV channel projection to match query dimension
        self.bev_proj = nn.Linear(bev_dim, query_dim)

        self.pos_encoding = nn.Parameter(torch.randn(bev_hw * bev_hw, query_dim))

        # Use multi-head attention for cross-attention
        self.attn = nn.MultiheadAttention(embed_dim=query_dim, num_heads=4, batch_first=True)

        # Encoder：从 query features 到统一维度
        self.encoder = nn.Sequential(
            nn.Linear(query_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        # Decoder：从 query features 恢复出空间特征图
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_queries * 128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            # 第一层：上采样到 [batch, 64, 50, 50]
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2,
                        output_padding=1),


            # 第二层：上采样到 [batch, 32, 100, 100]
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2,
                        output_padding=1),

            # 第三层：上采样到 [batch, 16, 200, 200]
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,
                        output_padding=1),
            # 输出层：调整通道数到 2 并应用 Sigmoid 激活函数
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
            nn.Sigmoid()

        )

    def forward(self, bev_feat):
        """
        bev_feat: [B, 1024, 25, 25]
        return: encoded_query_feats [B, N, 128], decoded_outputs [B, N, 2, H, W]
        """
        B, C, H, W = bev_feat.shape
        assert H == self.bev_hw and W == self.bev_hw

        # [B, 625, 1024] → [B, 625, query_dim]
        bev_feat_flat = bev_feat.view(B, C, -1).transpose(1, 2)  # [B, 625, C]
        bev_feat_proj = self.bev_proj(bev_feat_flat) + self.pos_encoding.unsqueeze(0)             # [B, 625, query_dim]

        # Expand queries: [B, num_queries, query_dim]
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Cross-attention
        attn_output, _ = self.attn(queries, bev_feat_proj, bev_feat_proj)  # [B, N, query_dim]

        # Encode each query feature
        encoded_queries = self.encoder(attn_output)  # [B, N, 128]

        # # Decode: loop over N queries
        # decoded_outputs = []
        # for i in range(self.num_queries):
        #     decoded_outputs.append(decoded.unsqueeze(1))      # [B, 1, 2, H, W]
        # decoded_outputs = torch.cat(decoded_outputs, dim=1)    # [B, N, 2, H, W]


        decoded = self.decoder(encoded_queries)  # [B, 2, H, W]
        return encoded_queries, decoded


class VoxelsSumming(torch.autograd.Function):
    """Adapted from https://github.com/nv-tlabs/lift-splat-shoot/blob/master/src/tools.py#L193"""
    """
    VoxelsSumming类是一个自定义的Pytorch自动梯度函数，用于在特定集合位置上对特征进行聚合，主要用于BEV特征空间中的特征聚合问题
    """

    @staticmethod
    def forward(ctx, x, geometry, ranks):
        """The features `x` and `geometry` are ranked by voxel positions."""
        # Cumulative sum of all features.
        x = x.cumsum(0)

        # Indicates the change of voxel.
        mask = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        # 量化后有些位置跑到了一个体素内，这里的mask用于标记哪些位置是体素发生变化的地方。
        # 这里记录的是体素变化前的那个位置（不是体素变化后的位置），这也是indices[mask] -= 1的原因，因为最后一个没有变化的位置已经+1了，需要回退回去
        mask[:-1] = ranks[1:] != ranks[:-1]

        x, geometry = x[mask], geometry[mask]
        # Calculate sum of features within a voxel. 计算每个体素内的特征和：通过累积和相减得到
        x = torch.cat((x[:1], x[1:] - x[:-1]))

        ctx.save_for_backward(mask) # 保存mask以便在反向传播中使用
        ctx.mark_non_differentiable(geometry) # 标记geometry是不可微分的，因为它不会影响损失函数的梯度

        return x, geometry

    @staticmethod
    def backward(ctx, grad_x, grad_geometry):
        (mask,) = ctx.saved_tensors # 恢复mask
        # Since the operation is summing, we simply need to send gradient
        # to all elements that were part of the summation process.
        indices = torch.cumsum(mask, 0)
        indices[mask] -= 1

        output_grad = grad_x[indices] # 将体素梯度分配给每个特征

        return output_grad, None, None


class LssBevModel(nn.Module):
    def __init__(self, bev_cfg: BEVConfig, mode="standard", use_dropout=True):
        super().__init__()

        self.bev_cfg = bev_cfg

        if mode == "standard":
            self.bev_x_bound = bev_cfg.bev_x_bound
            self.bev_y_bound = bev_cfg.bev_y_bound
            self.bev_z_bound = bev_cfg.bev_z_bound
            self.d_bound = bev_cfg.d_bound
        else:
            self.bev_x_bound = bev_cfg.bev_x_bound_near
            self.bev_y_bound = bev_cfg.bev_y_bound_near
            self.bev_z_bound = bev_cfg.bev_z_bound_near
            self.d_bound = bev_cfg.d_bound_near

        bev_res, bev_start_pos, bev_dim = self.calculate_birds_eye_view_parameters(self.bev_x_bound,
                                                                                   self.bev_y_bound,
                                                                                   self.bev_z_bound)


        self.bev_res = nn.Parameter(bev_res, requires_grad=False)
        self.bev_start_pos = nn.Parameter(bev_start_pos, requires_grad=False)
        self.bev_dim = nn.Parameter(bev_dim, requires_grad=False)

        self.frustum = self.create_frustum()
        self.depth_channel, _, _, _ = self.frustum.shape
        self.cam_encoder = CamEncoder(use_dropout)

    def calculate_birds_eye_view_parameters(self, x_bounds, y_bounds, z_bounds):
        """
        Parameters
        ----------
            x_bounds: Forward direction in the ego-car.
            y_bounds: Sides
            z_bounds: Height

        Returns
        -------
            bev_resolution: Bird's-eye view bev_resolution
            bev_start_position: Bird's-eye view first element
            bev_dimension: Bird's-eye view tensor spatial dimension
        """
        bev_resolution = torch.tensor([row[2] for row in [x_bounds, y_bounds, z_bounds]])
        bev_start_position = torch.tensor([row[0] + row[2] / 2.0 for row in [x_bounds, y_bounds, z_bounds]])
        bev_dimension = torch.tensor([(row[1] - row[0]) / row[2] for row in [x_bounds, y_bounds, z_bounds]],
                                     dtype=torch.long)

        return bev_resolution, bev_start_position, bev_dimension

    def create_frustum(self):
        h, w = self.bev_cfg.input_pv_size
        down_sample_h, down_sample_w = h // self.bev_cfg.frustum_down_sample, w // self.bev_cfg.frustum_down_sample

        depth_grid = torch.arange(*self.d_bound, dtype=torch.float)
        depth_grid = depth_grid.view(-1, 1, 1).expand(-1, down_sample_h, down_sample_w)
        depth_slice = depth_grid.shape[0]

        x_grid = torch.linspace(0, w - 1, down_sample_w, dtype=torch.float)
        x_grid = x_grid.view(1, 1, down_sample_w).expand(depth_slice, down_sample_h, down_sample_w)
        y_grid = torch.linspace(0, h - 1, down_sample_h, dtype=torch.float)
        y_grid = y_grid.view(1, down_sample_h, 1).expand(depth_slice, down_sample_h, down_sample_w)

        frustum = torch.stack((x_grid, y_grid, depth_grid), -1)

        return nn.Parameter(frustum, requires_grad=False)

    def get_geometry(self, intrinsics, extrinsics):
        # # 转换前extrinsics为vehicle2camera
        # extrinsics = torch.inverse(extrinsics).cuda()

        # extrinsics为camera2vehicle
        rotation, translation = extrinsics[..., :3, :3], extrinsics[..., :3, 3]
        b, n, _ = translation.shape

        points = self.frustum.unsqueeze(0).unsqueeze(0).unsqueeze(-1).cuda()
        points = torch.cat((points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
                            points[:, :, :, :, :, 2:3]), 5)
        combine_transform = rotation.matmul(torch.inverse(intrinsics)).cuda()
        points = combine_transform.view(b, n, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += translation.view(b, n, 1, 1, 1, 3)

        return points

    def encoder_forward(self, images):
        b, n, c, h, w = images.shape
        images = images.view(b * n, c, h, w)

        x, depth = self.cam_encoder(images)

        depth_prob = None
        if self.bev_cfg.use_depth_distribution:
            depth_prob = depth.softmax(dim=1)
            x = depth_prob.unsqueeze(1) * x.unsqueeze(2)
        else:
            x = x.unsqueeze(2).repeat(1, 1, self.depth_channel, 1, 1)

        x = x.view(b, n, *x.shape[1:])
        x = x.permute(0, 1, 3, 4, 5, 2)
        return x, depth_prob

    def proj_bev_feature_bev_fusion(self, geom, image_feature):
        batch, n, d, h, w, c = image_feature.shape
        N = n * d * h * w

        N *= batch
        # flatten image_feature
        image_feature = image_feature.reshape(N, c)

        # flatten indices
        geom = ((geom - (self.bev_start_pos - self.bev_res / 2.0)) / self.bev_res).long()
        geom = geom.view(N, 3)
        batch_ix = torch.cat(
            [
                torch.full([N // batch, 1], ix, device=image_feature.device, dtype=torch.long)
                for ix in range(batch)
            ]
        )
        geom = torch.cat((geom, batch_ix), 1)

        # filter out points that are outside box
        kept = (
                (geom[:, 0] >= 0)
                & (geom[:, 0] < self.bev_dim[0])
                & (geom[:, 1] >= 0)
                & (geom[:, 1] < self.bev_dim[1])
                & (geom[:, 2] >= 0)
                & (geom[:, 2] < self.bev_dim[2])
        )
        image_feature = image_feature[kept]
        geom = geom[kept]

        image_feature = bev_pool(image_feature, geom, batch, self.bev_dim[2], self.bev_dim[0], self.bev_dim[1])

        # collapse Z
        final = torch.cat(image_feature.unbind(dim=2), 1)

        return final

    def proj_bev_feature_lss(self, geom, image_feature):
        batch, n, d, h, w, c = image_feature.shape
        N = n * d * h * w

        output = torch.zeros((batch, c, self.bev_dim[0], self.bev_dim[1]),
                             dtype=torch.float, device=image_feature.device)
        for b in range(batch):
            image_feature_b = image_feature[b]
            geom_b = geom[b]

            x_b = image_feature_b.reshape(N, c)

            geom_b = ((geom_b - (self.bev_start_pos - self.bev_res / 2.0)) / self.bev_res)  # 将坐标原点平移到BEV左上角并进行量化处理
            geom_b = geom_b.view(N, 3).long()

            # 去除BEV边界外的内容
            mask = ((geom_b[:, 0] >= 0) & (geom_b[:, 0] < self.bev_dim[0])
                    & (geom_b[:, 1] >= 0) & (geom_b[:, 1] < self.bev_dim[1])
                    & (geom_b[:, 2] >= 0) & (geom_b[:, 2] < self.bev_dim[2]))
            x_b = x_b[mask]
            geom_b = geom_b[mask]

            ranks = ((geom_b[:, 0] * (self.bev_dim[1] * self.bev_dim[2])
                      + geom_b[:, 1] * self.bev_dim[2]) + geom_b[:, 2])  # 计算每个有效点在BEV空间中的唯一排序索引ranks
            sorts = ranks.argsort()  # 找到排序索引
            x_b, geom_b, ranks = x_b[sorts], geom_b[sorts], ranks[sorts]

            x_b, geom_b = VoxelsSumming.apply(x_b, geom_b, ranks)  # 聚合相同体素的特征值

            bev_feature = torch.zeros((self.bev_dim[2], self.bev_dim[0], self.bev_dim[1], c),
                                      device=image_feature_b.device)
            bev_feature[geom_b[:, 2], geom_b[:, 0], geom_b[:, 1]] = x_b
            tmp_bev_feature = bev_feature.permute((0, 3, 1, 2)).squeeze(0)
            output[b] = tmp_bev_feature

        return output

    def calc_bev_feature(self, images, intrinsics, extrinsics):
        import time
        # t1 = time.time()
        geom = self.get_geometry(intrinsics, extrinsics)  # 根据内外参，将camera下的点云转化为ego下的点云
        # t2 = time.time()

        x, pred_depth = self.encoder_forward(images)  # 图像特征编码 [batch_size, camera_channel_size, depth_channel, ?width_channel, ?height_channel, feature_channel]

        t3 = time.time()
        bev_feature = self.proj_bev_feature_lss(geom, x)  if not self.bev_cfg.use_bev_fusion else self.proj_bev_feature_bev_fusion(geom, x)# 将图像特征转换为BEV特征

        # t4 = time.time()

        # print("tt: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3))

        return bev_feature, pred_depth

    def forward(self, images, intrinsics, extrinsics):
        bev_feature, pred_depth = self.calc_bev_feature(images, intrinsics, extrinsics)
        return bev_feature, pred_depth


class CamEncoder(nn.Module):
    def __init__(self, use_dropout=False):
        super().__init__()
        self.network = nn.Sequential(
            # 第一个下采样阶段 [256x256 -> 128x128]
            ConvBlock(256, 3, 4, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(128, 4, 8, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            # 第二个下采样阶段 [128x128 -> 64x64]
            ConvBlock(128, 8, 16, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(64, 16, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            # 第三个下采样阶段 [64x64 -> 32x32]
            ConvBlock(64, 32, 64, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            # ConvBlock(32, 64, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            # ConvBlock(32, 128, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            # ConvBlock(32, 256, 128, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            # ConvBlock(32, 128, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.5) if use_dropout else nn.Identity(),
        )


    def forward(self, x):
        return self.network(x), None


class PerceptionModel(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=True):
        super().__init__()

        self.agent_cfg = agent_cfg

        self.use_dropout = use_dropout
        self.lss_bev_model = LssBevModel(self.agent_cfg.bev, mode="standard", use_dropout=self.use_dropout)


        # if self.agent_cfg.actor_nn.use_near_field_occ:
        #     self.near_lss_bev_model = LssBevModel(self.agent_cfg.bev, mode="near", use_dropout=self.use_dropout)

        self.image_res_encoder = BevEncoder(self.use_dropout)

        if self.agent_cfg.actor_nn.use_2d_feature:
            self.occ_head = OCCHead2D(self.use_dropout)
            self.psd_head = PSDHead2D(self.use_dropout)
            self.bev_head = BEVFeature2D(use_dropout=self.use_dropout)
        else:
            self.occ_head = OCCHead(self.use_dropout)
            self.psd_head = PSDHead(self.use_dropout)
            self.bev_head = BEVFeature(use_dropout=self.use_dropout)




        # self.occ_head = OCCHeadAttention(use_dropout=self.use_dropout)
        # self.psd_head = PSDHeadAttention(use_dropout=self.use_dropout)
        # self.bev_head = BEVFeaureAttention(use_dropout=self.use_dropout)

        # self.image_res_encoder = UNetBevEncoder(self.use_dropout)
        # self.occ_head = UNetOCCHead(self.use_dropout)
        # self.psd_head = UNetPSDHead(self.use_dropout)




        # if self.agent_cfg.actor_nn.use_near_field_occ:
        #     self.image_res_encoder_near_field = NearFieldBevEncoder(self.use_dropout)
        #     self.occ_head_near_field = NearFieldOCCHead(self.use_dropout)


        # if self.agent_cfg.actor_nn.use_freespace:
        #     self.free_space_head = FreeSpace(self.use_dropout)


    def forward(self, data):
        # import time
        # t1 = time.time()
        images = data['img_e2e'].to(self.agent_cfg.device, non_blocking=True)
        intrinsics = data['intrinsics'].to(self.agent_cfg.device, non_blocking=True)
        extrinsics = data['extrinsics'].to(self.agent_cfg.device, non_blocking=True)

        # camera_back = images[:, -1, ...].to(self.agent_cfg.device, non_blocking=True)


        # t2 = time.time()
        bev_feature, _ = self.lss_bev_model(images, intrinsics, extrinsics)
        # t3 = time.time()
        bev_raw_feature = self.image_res_encoder(bev_feature, flatten=False)
        # t4 = time.time()
        enc_only = getattr(self.agent_cfg.actor_nn, "actor_perception_encoder_only_forward", False)
        if enc_only:
            if not self.agent_cfg.actor_nn.use_2d_feature:
                raise ValueError(
                    "actor_perception_encoder_only_forward requires actor_nn.use_2d_feature=True"
                )
            occ_feature_encoder = self.occ_head.encoder(bev_raw_feature)
            psd_feature_encoder = self.psd_head.encoder(bev_raw_feature)
            occ_map, psd_map = None, None
        else:
            occ_feature_encoder, occ_map = self.occ_head(bev_raw_feature)
            psd_feature_encoder, psd_map = self.psd_head(bev_raw_feature)
        # t5 = time.time()
        # t6 = time.time()

        # BEV 支路本身无「解码成图」的 decoder，仅 encoder 塔；不更新权重由 SAC freeze 控制
        bev_feature_encoder = self.bev_head(bev_raw_feature)

        # print("time cost: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3), " ", 1000 * (t5 - t4), " ", 1000 * (t6 - t5) )

        # free_space_feature = None
        # if self.agent_cfg.actor_nn.use_freespace:
        #     free_space_feature = self.free_space_head(occ_feature_encoder)

        # occ_feature_encoder_near_field, occ_map_near_field = None, None
        # near_bev_feature, near_pred_depth = self.near_lss_bev_model(images, intrinsics, extrinsics)
        # bev_feature_encoder_near_field = self.image_res_encoder_near_field(near_bev_feature)
        # occ_feature_encoder_near_field, occ_map_near_field = self.occ_head_near_field(bev_feature_encoder_near_field)

        perception_info = {
            "bev_encoder_feature": bev_feature_encoder,
            "occ_encoder_feature": occ_feature_encoder,
            "occ_decoder_map": occ_map,
            "psd_encoder_feature": psd_feature_encoder,
            "psd_decoder_map": psd_map,
        }

        # return bev_feature_encoder, pred_depth, occ_feature_encoder, psd_feature_encoder, occ_map, psd_map, free_space_feature, occ_feature_encoder_near_field, occ_map_near_field
        return perception_info


class TargetSelectorModel(nn.Module):
    def __init__(self, bev_cfg: BEVConfig, use_dropout=True):
        super(TargetSelectorModel, self).__init__()

        self.bev_cfg = bev_cfg

        self.select_map_encoder = nn.Sequential(
            ConvBlock(400, 1, 4, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(200, 4, 8, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(100, 8, 16, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(50, 16, 32, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(25, 32, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.psd_map_encoder = nn.Sequential(
            ConvBlock(400, 1, 4, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(200, 4, 8, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(100, 8, 16, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(50, 16, 32, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(25, 32, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


        self.fusion_net_encoder = nn.Sequential(
            ConvBlock(25, 32 + 32, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.fusion_net_decoder = nn.Sequential(
            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2, output_padding=1),
            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2, output_padding=1),
            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2, output_padding=1),
            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,  output_padding=1),
            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, psd_feature, select_map, encoder_only=False):

        if select_map.shape[1] == 3:  # 检查第二维的大小是否为 3
            select_map = select_map[:, :1, ...]

        slot_feature_2d = psd_feature.to("cuda", non_blocking=True)

        select_map = select_map.to("cuda", non_blocking=True)
        select_feature = self.select_map_encoder(select_map)

        fuse_input = torch.cat([select_feature, slot_feature_2d], dim=1)  # (B, 16, H, W)

        target_encoder_feature = self.fusion_net_encoder(fuse_input)
        if encoder_only:
            target_decoder_map = None
        else:
            target_decoder_map = self.fusion_net_decoder(target_encoder_feature)

        target_info = {
            "target_encoder_feature": target_encoder_feature,
            "target_decoder_map": target_decoder_map,
        }


        # return target_feature, reconstruction_select_input, predicted_target_map
        return target_info


class TargetSelectorModel1D(nn.Module):
    def __init__(self, bev_cfg: BEVConfig, use_dropout=True):
        super(TargetSelectorModel1D, self).__init__()

        self.bev_cfg = bev_cfg

        self.select_map_encoder = nn.Sequential(
            ConvBlock(400, 1, 4, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(200, 4, 8, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(100, 8, 16, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(50, 16, 32, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(25, 32, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.psd_map_encoder = nn.Sequential(
            ConvBlock(400, 1, 4, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(200, 4, 8, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(100, 8, 16, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(50, 16, 32, kernel_size=3, stride=2, padding=1, use_shortcut=True),
            ConvBlock(25, 32, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )


        self.fusion_net_encoder = nn.Sequential(
            ConvBlock(25, 32 + 32, 64, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 64, 32, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            nn.Flatten(),
            nn.Linear(32 * 25 * 25, 128),

            nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )

        self.fusion_net_decoder = nn.Sequential(
            nn.Linear(128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            DeConvBlock(image_size=25, in_channels=32, out_channels=16, kernel_size=5, stride=2, padding=2, output_padding=1),

            DeConvBlock(image_size=50, in_channels=16, out_channels=8, kernel_size=5, stride=2, padding=2, output_padding=1),

            DeConvBlock(image_size=100, in_channels=8, out_channels=4, kernel_size=5, stride=2, padding=2, output_padding=1),

            DeConvBlock(image_size=200, in_channels=4, out_channels=2, kernel_size=5, stride=2, padding=2,  output_padding=1),

            nn.Conv2d(2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, slot_map, select_map, encoder_only=False):
        """
        slot_map: (B, 1, 200, 200) -> 全局车位热力图
        select_map: (B, 1, 200, 200) -> 选择位置热力图
        """

        if select_map.shape[1] == 3:  # 检查第二维的大小是否为 3
            select_map = select_map[:, :1, ...]

        slot_map = slot_map.to("cuda", non_blocking=True)
        select_map = select_map.to("cuda", non_blocking=True)

        # 通过 CNN 提取 select_map (输入目标图) 结构特征 (变成 16 通道)
        select_feature = self.select_map_encoder(select_map)


        slot_feature_2d = self.psd_map_encoder(slot_map)

        fuse_input = torch.cat([select_feature, slot_feature_2d], dim=1)  # (B, 16, H, W)

        target_encoder_feature = self.fusion_net_encoder(fuse_input)
        if encoder_only:
            target_decoder_map = None
        else:
            target_decoder_map = self.fusion_net_decoder(target_encoder_feature)

        target_info = {
            "target_encoder_feature": target_encoder_feature.unsqueeze(1),
            "target_decoder_map": target_decoder_map,
        }


        # return target_feature, reconstruction_select_input, predicted_target_map
        return target_info
