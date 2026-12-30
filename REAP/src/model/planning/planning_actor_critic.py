import torch
from torch import nn
from einops import rearrange

from src.model.utils.basic_model import Transformer

from src.model.utils.basic_model import ConvBlock, DeConvBlock

class PlanningModelTr(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, n_features, hidden_dim, output_dim, mode="actor", predict_obs_std=False):
        super().__init__()

        self.type_embed = nn.Parameter(torch.randn(1, n_features, dim))

        self.encoder = Transformer(dim, depth, heads, dim_head, mlp_dim,)
        self.output = nn.Sequential(
            nn.Linear(n_features*dim, hidden_dim),

            # nn.ReLU(),
            # nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            # nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim, bias=True),
        )

        self.mode = mode
        self.predict_obs_std = predict_obs_std

        if self.predict_obs_std and self.mode == "actor":
            self.std_output = nn.Sequential(
                # nn.Linear(n_features * dim, hidden_dim),
                # nn.ReLU(),
                # nn.Linear(hidden_dim, output_dim),
                nn.Linear(n_features * dim, hidden_dim, bias=True),
                nn.GELU(),
                # nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim, bias=True),

            )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x + self.type_embed
        x = self.encoder(x)
        x = rearrange(x, 'b n d -> b (n d)')

        if self.predict_obs_std and self.mode == "actor":
            return self.output(x), self.std_output(x)
        else:
            return self.output(x), None


class PlanningModel(nn.Module):
    def __init__(self, hidden_dim, output_dim, feature_num, mode="actor", predict_obs_std=False):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBlock(25, feature_num * 32, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),
            ConvBlock(25, 256, 256, kernel_size=3, stride=1, padding=1, use_shortcut=True),

            # nn.Dropout(0.2) if use_dropout else nn.Identity(),
        )
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 25 * 25, hidden_dim),
            nn.GELU(),
            # nn.Linear(128, hidden_dim),
            # nn.GELU(),
            nn.Linear(hidden_dim, output_dim, bias=True),
        )

        self.mode = mode
        self.predict_obs_std = predict_obs_std

        if self.predict_obs_std and self.mode == "actor":
            self.std_output = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 25 * 25, hidden_dim),
                nn.GELU(),
                # nn.Linear(128, hidden_dim, bias=True),
                # nn.GELU(),
                # nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim, bias=True),

            )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.encoder(x)

        if self.predict_obs_std and self.mode == "actor":
            return self.output(x), self.std_output(x)
        else:
            return self.output(x), None


class MLPActionPredictor(nn.Module):
    def __init__(self, input_dim=128, n_features=4, hidden_dim=128, output_dim=2):
        super().__init__()

        self.model = nn.Sequential(
            nn.LayerNorm(input_dim),  # 对每个特征做标准化
            nn.Flatten(start_dim=1),  # [B, 4, 128] -> [B, 512]
            nn.Linear(n_features * input_dim, hidden_dim),  # [B, 512] -> [B, hidden]
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)  # -> [B, 动作维度]
        )

    def forward(self, x):
        return self.model(x)


class ActionNormalizer(nn.Module):
    def __init__(self, action_bias, action_scale):
        super().__init__()
        self.bias = action_bias
        self.scale = action_scale

    def forward(self, action):
        return (action - self.bias) / (self.scale + 1e-6)



class GaussianPolicyMLP(nn.Module):
    def __init__(self, input_dim=128, n_features=4, hidden_dim=128, action_dim=2):
        super().__init__()

        self.base = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Flatten(start_dim=1),  # [B, 4, 128] -> [B, 512]
            nn.Linear(n_features * input_dim, hidden_dim),
            nn.ReLU()
        )

        # 输出动作的 mean 和 log_std
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        features = self.base(x)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, min=-5.0, max=2.0)  # 避免数值不稳定

        return torch.concat([mean, log_std], dim=1)
