import torch
from torch import nn
from timm.models.layers import trunc_normal_

from src.model.utils.basic_model import ConvBlock

class TransformerTrajectoryDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_nums = 1200
        self.append_token = 3
        self.tf_de_dim = 256
        self.tf_de_dropout = 0.05
        self.autoregressive_points = 30
        self.item_number = 2
        self.tf_de_heads = 4
        self.tf_de_layers = 4

        self.PAD_token = self.token_nums + self.append_token - 1

        self.embedding = nn.Embedding(self.token_nums + self.append_token, self.tf_de_dim)
        self.pos_drop = nn.Dropout(self.tf_de_dropout)

        self.pos_embed = nn.Parameter(torch.randn(1, self.item_number * self.autoregressive_points + 2, self.tf_de_dim) * .02)

        tf_layer = nn.TransformerDecoderLayer(d_model=self.tf_de_dim, nhead=self.tf_de_heads)
        self.tf_decoder = nn.TransformerDecoder(tf_layer, num_layers=self.tf_de_layers)
        self.output = nn.Linear(self.tf_de_dim, self.token_nums + self.append_token)


        self.init_weights()

    def init_weights(self):
        for name, p in self.named_parameters():
            if 'pos_embed' in name:
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        trunc_normal_(self.pos_embed, std=.02)

    def create_mask(self, tgt):
        tgt_mask = (torch.triu(torch.ones((tgt.shape[1], tgt.shape[1]), device="cuda")) == 1).transpose(0, 1)
        tgt_mask = tgt_mask.float().masked_fill(tgt_mask == 0, float('-inf')).masked_fill(tgt_mask == 1, float(0.0))
        tgt_padding_mask = (tgt == self.PAD_token)

        return tgt_mask, tgt_padding_mask

    def decoder(self, encoder_out, tgt_embedding, tgt_mask, tgt_padding_mask):
        encoder_out = encoder_out.transpose(0, 1)
        tgt_embedding = tgt_embedding.transpose(0, 1)
        pred_traj_points = self.tf_decoder(tgt=tgt_embedding,
                                           memory=encoder_out,
                                           tgt_mask=tgt_mask,
                                           tgt_key_padding_mask=tgt_padding_mask)
        pred_traj_points = pred_traj_points.transpose(0, 1)
        return pred_traj_points

    def forward(self, encoder_out, tgt):
        tgt = tgt[:, :-1]
        tgt_mask, tgt_padding_mask = self.create_mask(tgt)

        tgt_embedding = self.embedding(tgt)
        tgt_embedding = self.pos_drop(tgt_embedding + self.pos_embed)

        pred_traj_points = self.decoder(encoder_out, tgt_embedding, tgt_mask, tgt_padding_mask)
        pred_traj_points = self.output(pred_traj_points)
        return pred_traj_points

    def predict(self, encoder_out, tgt):
        length = tgt.size(1)
        padding_num = self.item_number * self.autoregressive_points + 2 - length

        offset = 1
        if padding_num > 0:
            padding = torch.ones(tgt.size(0), padding_num).fill_(self.PAD_token).long().to('cuda')
            tgt = torch.cat([tgt, padding], dim=1)

        tgt_mask, tgt_padding_mask = self.create_mask(tgt)

        tgt_embedding = self.embedding(tgt)
        tgt_embedding = tgt_embedding + self.pos_embed

        pred_traj_points = self.decoder(encoder_out, tgt_embedding, tgt_mask, tgt_padding_mask)
        pred_traj_points = self.output(pred_traj_points)[:, length - offset, :]

        pred_traj_points = torch.softmax(pred_traj_points, dim=-1)
        pred_traj_points = pred_traj_points.argmax(dim=-1).view(-1, 1)
        return pred_traj_points


class GRUTrajectoryDecoder(nn.Module):
    def __init__(self):
        super(GRUTrajectoryDecoder, self).__init__()

        self.autoregressive_points = 30
        self.hidden_dim = 3000
        self.final_dim = [25, 25]
        self.predict_item_number = 2
        feature_num = 4

        self.embedding = nn.Sequential(
            ConvBlock(25, feature_num * 32, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 256, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            nn.Flatten(),
            nn.Linear(256 * 25 * 25, self.hidden_dim),
            nn.GELU(),
        )

        self.decoder = nn.GRUCell(input_size=self.predict_item_number, hidden_size=self.hidden_dim)

        self.output = nn.Linear(self.hidden_dim, self.predict_item_number)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, encoder_ret):
        encoder_embedding = self.embedding(encoder_ret)

        output_wp = list()

        x = torch.zeros(size=(encoder_ret.shape[0], self.predict_item_number), dtype=encoder_embedding.dtype).cuda()

        for _ in range(self.autoregressive_points):
            x_in = x
            encoder_embedding = self.decoder(x_in, encoder_embedding)
            dx = self.output(encoder_embedding)
            x = dx[:, :] + x
            output_wp.append(x[:, :])

        pred_wp = torch.stack(output_wp, dim=1)
        return pred_wp
