
import sys
import torch

from src.config.config_utils import CriticConfig
from src.config.configs import AgentConfig

sys.path.append("../..")
from src.model.utils.basic_model import CustomLayerNorm


import torch.nn as nn

class ImgEncoder(nn.Module):
    def __init__(self, use_2d_feature, use_dropout):
        super().__init__()

        leaky_value = 0.2

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=5, stride=2, padding=2),  # 200 -> 100

            # nn.InstanceNorm2d(num_features=4, affine=True),
            CustomLayerNorm([2, 200, 200], elementwise_affine=False),
            # CustomLayerNorm(4),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.Conv2d(2, 4, kernel_size=5, stride=2, padding=2),  # 100 -> 50
            # nn.LayerNorm([8, 100, 100]),
            # nn.InstanceNorm2d(num_features=8, affine=True),
            CustomLayerNorm([4, 100, 100], elementwise_affine=False),
            # CustomLayerNorm(8),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.Conv2d(4, 8, kernel_size=5, stride=2, padding=2),  # 50 -> 25
            # nn.LayerNorm([16, 50, 50]),
            # nn.InstanceNorm2d(num_features=16, affine=True),
            CustomLayerNorm([8, 50, 50], elementwise_affine=False),
            # CustomLayerNorm(16),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=2),  # 50 -> 25
            # nn.LayerNorm([16, 50, 50]),
            # nn.InstanceNorm2d(num_features=16, affine=True),
            CustomLayerNorm([16, 50, 50], elementwise_affine=False),
            # CustomLayerNorm(16),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),  # 50 -> 25
            # nn.InstanceNorm2d(num_features=16, affine=True),
            CustomLayerNorm([32, 25, 25], elementwise_affine=False),
            # CustomLayerNorm(16),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.Linear(32 * 25 * 25, 128) if not use_2d_feature else nn.Sequential(),

            nn.Dropout(0.35) if use_dropout else nn.Sequential(),
        )


    def forward(self, x):
        x = self.encoder(x)
        mean = x
        return mean, None


class ImgDecoder(nn.Module):
    def __init__(self, use_2d_feature, use_dropout):
        super().__init__()

        leaky_value = 0.2

        self.decoder = nn.Sequential(
            nn.Linear(128, 32 * 25 * 25) if not use_2d_feature else nn.Sequential(),
            nn.Unflatten(1, (32, 25, 25)) if not use_2d_feature else nn.Sequential(),

            nn.ConvTranspose2d(32, 16, 5, stride=2, padding=2, output_padding=1),  # 25->50
            # nn.InstanceNorm2d(num_features=8, affine=True),
            CustomLayerNorm([16, 50, 50], elementwise_affine=False),
            # CustomLayerNorm(8),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.ConvTranspose2d(16, 8, 5, stride=2, padding=2, output_padding=1),  # 50->100
            # nn.LayerNorm([4, 100, 100]),
            # nn.InstanceNorm2d(num_features=4, affine=True),
            CustomLayerNorm([8, 100, 100], elementwise_affine=False),
            # CustomLayerNorm(4),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.ConvTranspose2d(8, 4, 5, stride=2, padding=2, output_padding=1),  # 100->200
            # nn.LayerNorm([2, 200, 200]),
            # nn.InstanceNorm2d(num_features=2, affine=True),
            CustomLayerNorm([4, 200, 200], elementwise_affine=False),
            # CustomLayerNorm(2),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.ConvTranspose2d(4, 2, 5, stride=2, padding=2, output_padding=1),  # 100->200
            # nn.LayerNorm([2, 400, 400]),
            # nn.InstanceNorm2d(num_features=2, affine=True),
            CustomLayerNorm([2, 400, 400], elementwise_affine=False),
            # CustomLayerNorm(2),
            nn.LeakyReLU(leaky_value),
            # nn.ReLU(inplace=True),

            nn.Conv2d(2, 1, 3, padding=1),
            nn.Sigmoid(),

            nn.Dropout(0.35) if use_dropout else nn.Sequential(),

        )

    def forward(self, z):
        return self.decoder(z)


class NearFieldImgEncoder(nn.Module):
    def __init__(self, use_dropout):
        super().__init__()

        leaky_value = 0.2

        self.encoder = nn.Sequential(
            # 输入尺寸: (1, 200, 200)
            nn.Conv2d(1, 2, kernel_size=5, stride=2, padding=2),  # 200 -> 100
            CustomLayerNorm([2, 400, 400], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(2, 4, kernel_size=5, stride=2, padding=2),  # 100 -> 50
            CustomLayerNorm([4, 200, 200], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(4, 8, kernel_size=5, stride=2, padding=2),  # 50 -> 25
            CustomLayerNorm([8, 100, 100], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(8, 16, kernel_size=5, stride=2, padding=2),  # 50 -> 25
            CustomLayerNorm([16, 50, 50], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),  # 50 -> 25
            CustomLayerNorm([32, 25, 25], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Flatten(),
            nn.Linear(32 * 25 * 25, 128),
            nn.Sequential(nn.Dropout(0.35)) if use_dropout else nn.Sequential()
        )


    def forward(self, x):
        x = self.encoder(x)
        mean = x
        return mean, None


class NearFieldImgDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        leaky_value = 0.2

        self.decoder = nn.Sequential(
            nn.Linear(128, 32 * 25 * 25),
            nn.Unflatten(1, (32, 25, 25)),

            nn.ConvTranspose2d(32, 16, 5, stride=2, padding=2, output_padding=1),  # 25->50
            CustomLayerNorm([16, 50, 50], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.ConvTranspose2d(16, 8, 5, stride=2, padding=2, output_padding=1),  # 50->100
            CustomLayerNorm([8, 100, 100], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.ConvTranspose2d(8, 4, 5, stride=2, padding=2, output_padding=1),  # 100->200
            CustomLayerNorm([4, 200, 200], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.ConvTranspose2d(4, 2, 5, stride=2, padding=2, output_padding=1),  # 100->200
            CustomLayerNorm([2, 400, 400], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.ConvTranspose2d(2, 1, 5, stride=2, padding=2, output_padding=1),  # 100->200
            CustomLayerNorm([1, 800, 800], elementwise_affine=False),
            nn.LeakyReLU(leaky_value),

            nn.Conv2d(1, 1, 3, padding=1),
            nn.Sigmoid()
        )


    def forward(self, z):
        return self.decoder(z)


class NearField_AE_Conv(nn.Module):
    def __init__(self, use_dropout=False):

        super(NearField_AE_Conv, self).__init__()


        self.encoder = NearFieldImgEncoder(use_dropout)
        self.decoder = NearFieldImgDecoder()

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        mean, _ = self.encoder(x)
        return mean, self.decoder(mean)

    def embed(self, img):
        '''
        Input:
            img: torch.Tensor of shape (B, C, W, H)
        Return:
            embed_img: torch.Tensor of Shape (B, HIDDEN_SIZE)
        '''
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            embed_img, embed_std = self.encoder(img)
        return embed_img, None

    def save(self, path):
        torch.save(self, path)
        print('save model in: %s' % path)


class AE_Conv(nn.Module):
    def __init__(self, use_2d_feature, use_dropout=False):

        super(AE_Conv, self).__init__()
        # self.z_size = embed_size
        # img_shape, k, embed_size, c_conv_list, size_fc_list = (1, 200, 200), 3, 128, [4], [256]
        # self.encoder = ImgEncoder(img_shape, k, embed_size, c_conv_list, size_fc_list, use_tanh=False)
        # self.decoder = ImgDecoder(img_shape, k, embed_size, c_conv_list, size_fc_list, use_tanh=False)



        self.encoder = ImgEncoder(use_2d_feature=use_2d_feature, use_dropout=use_dropout)
        self.decoder = ImgDecoder(use_2d_feature=use_2d_feature, use_dropout=use_dropout)

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        mean, _ = self.encoder(x)
        return mean, self.decoder(mean)

    def embed(self, img):
        '''
        Input:
            img: torch.Tensor of shape (B, C, W, H)
        Return:
            embed_img: torch.Tensor of Shape (B, HIDDEN_SIZE)
        '''
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            embed_img, embed_std = self.encoder(img)
        return embed_img, None

    def save(self, path):
        torch.save(self, path)
        print('save model in: %s' % path)


class AEPerceptionModel(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=True):
        super().__init__()
        self.use_dropout = use_dropout
        self.agent_cfg = agent_cfg
        self.bev_cfg = agent_cfg.bev

        if self.agent_cfg.critic_nn.use_target_map:
            if self.agent_cfg.critic_nn.use_critic_autoencoder:
                self.target_ae = AE_Conv(use_2d_feature=self.agent_cfg.critic_nn.use_2d_feature)
            else:
                self.target_ae = ImgEncoder(use_2d_feature=agent_cfg.critic_nn.use_2d_feature, use_dropout=use_dropout)

        if self.agent_cfg.critic_nn.use_occ:
            if self.agent_cfg.critic_nn.use_critic_autoencoder:
                self.occ_ae = AE_Conv(use_2d_feature=self.agent_cfg.critic_nn.use_2d_feature)
            else:
                self.occ_ae = ImgEncoder(use_2d_feature=agent_cfg.critic_nn.use_2d_feature, use_dropout=use_dropout)

        if self.agent_cfg.critic_nn.use_psd:
            if self.agent_cfg.critic_nn.use_critic_autoencoder:
                self.psd_ae = AE_Conv(use_2d_feature=self.agent_cfg.critic_nn.use_2d_feature)
            else:
                self.psd_ae = ImgEncoder(use_2d_feature=agent_cfg.critic_nn.use_2d_feature, use_dropout=use_dropout)

        # if self.agent_cfg.critic_nn.use_occ:
        #     if self.agent_cfg.critic_nn.use_critic_autoencoder:
        #         self.occ_near_ae = NearField_AE_Conv(use_dropout=use_dropout)
        #     else:
        #         self.occ_near_ae = NearFieldImgEncoder(use_dropout=use_dropout)

    @staticmethod
    def _ae_conv_encoder_only(ae_module, x):
        """仅跑 AE_Conv 的 encoder，不调用 decoder（与完整 AE 的 encoder 输出一致）。"""
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        mean, _ = ae_module.encoder(x)
        return mean, None

    def forward(self, data):
        (encoder_occ_feature, encoder_psd_feature, encoder_target_feature, encoder_occ_near_feature,
         occ_map, psd_map, reconstruction_target_map, occ_near_map) = None, None, None, None, None, None, None, None

        enc_only = getattr(self.agent_cfg.critic_nn, "critic_ae_encoder_only_forward", False)

        if self.agent_cfg.critic_nn.use_occ:
            occ_critic_input = data['occ_2d'][:,0:1,:].float().cuda()
            if self.agent_cfg.critic_nn.use_critic_autoencoder and enc_only:
                encoder_occ_feature, occ_map = self._ae_conv_encoder_only(self.occ_ae, occ_critic_input)
            else:
                encoder_occ_feature, occ_map = self.occ_ae(occ_critic_input)
                occ_map = occ_map if self.agent_cfg.critic_nn.use_critic_autoencoder else None

        if self.agent_cfg.critic_nn.use_target_map:
            target_critic_input = data['target_gt'][:,0:1,:].float().cuda()
            if self.agent_cfg.critic_nn.use_critic_autoencoder and enc_only:
                encoder_target_feature, reconstruction_target_map = self._ae_conv_encoder_only(self.target_ae, target_critic_input)
            else:
                encoder_target_feature, reconstruction_target_map = self.target_ae(target_critic_input)
                reconstruction_target_map = reconstruction_target_map if self.agent_cfg.critic_nn.use_critic_autoencoder else None
            # features.extend(self.two_dimension_reshape_to_token(encoder_target_feature))

        if self.agent_cfg.critic_nn.use_psd:
            psd_critic_input = data['psd_2d'][:, 0:1, :].float().cuda()
            if self.agent_cfg.critic_nn.use_critic_autoencoder and enc_only:
                encoder_psd_feature, psd_map = self._ae_conv_encoder_only(self.psd_ae, psd_critic_input)
            else:
                encoder_psd_feature, psd_map = self.psd_ae(psd_critic_input)
                psd_map = psd_map if self.agent_cfg.critic_nn.use_critic_autoencoder else None


        # if self.agent_cfg.critic_nn.use_occ:
        #     occ_near_critic_input = data['occ_2d_near'][:,0:1,:].float().cuda()
        #     encoder_occ_near_feature, occ_near_map = self.occ_near_ae(occ_near_critic_input)
        #     occ_near_map = occ_near_map if self.agent_cfg.critic_nn.use_critic_autoencoder else None

        if not self.agent_cfg.critic_nn.use_2d_feature:
            encoder_occ_feature = encoder_occ_feature.unsqueeze(1)
            encoder_psd_feature = encoder_psd_feature.unsqueeze(1)
            encoder_target_feature = encoder_target_feature.unsqueeze(1)


        ae_perception_info = {
            "occ_encoder_feature": encoder_occ_feature,
            "occ_decoder_map": occ_map,
            "psd_encoder_feature": encoder_psd_feature,
            "psd_decoder_map": psd_map,
            "target_encoder_feature": encoder_target_feature,
            "target_decoder_map": reconstruction_target_map,
        }

        # return encoder_occ_feature, encoder_psd_feature, encoder_target_feature, encoder_occ_near_feature, occ_map, psd_map, reconstruction_target_map, occ_near_map
        return ae_perception_info