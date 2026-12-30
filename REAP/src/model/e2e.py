import torch.nn as nn
from torch import cat
import torch
import numpy as np




from src.config.configs import AgentConfig
from src.model.planning.planning_actor_critic import PlanningModelTr, PlanningModel, ActionNormalizer
from src.model.planning.planning_trajectory import GRUTrajectoryDecoder, TransformerTrajectoryDecoder
from src.model.perception.perception_actor import PerceptionModel, TargetSelectorModel, TargetSelectorModel1D
from src.model.perception.perception_critic import AEPerceptionModel


class E2EModel(nn.Module):
    def __init__(self, agent_config: AgentConfig, mode, use_dropout=True, predict_obs_std=False):
        super().__init__()

        self.mode = mode

        self.agent_config = agent_config

        self.register_buffer(
            "action_scale",
            torch.tensor(
                (self.agent_config.action.action_space.high - self.agent_config.action.action_space.low) / 2.0,
                dtype=torch.float32,
            ).to(self.agent_config.device),
        )

        self.register_buffer(
            "action_bias",
            torch.tensor(
                (self.agent_config.action.action_space.high + self.agent_config.action.action_space.low) / 2.0,
                dtype=torch.float32,
            ).to(self.agent_config.device),
        )


        if mode == "actor":
            self.ac_config = self.agent_config.actor_nn
            self.n_modal = self.ac_config.n_modal
            
            self.log_std = nn.Parameter(
                -0 * torch.ones(1, self.agent_config.off_policy_config.action_dim),
                requires_grad=True
            )

            self.perception_model = PerceptionModel(agent_cfg=self.agent_config, use_dropout=use_dropout)

            if self.agent_config.actor_nn.use_2d_feature:
                self.target_selector_model = TargetSelectorModel(bev_cfg=self.agent_config.bev, use_dropout=use_dropout)
            else:
                self.target_selector_model = TargetSelectorModel1D(bev_cfg=self.agent_config.bev, use_dropout=use_dropout)


            self.bev_feature_encoder = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Tanh()
            )
            # if not self.agent_config.off_policy_config.predict_obs_std:
            #     self.log_std = nn.Parameter(-0 * torch.ones(1, self.agent_config.off_policy_config.action_dim),
            #                                 requires_grad=True).cuda()
                # self.log_std.requires_grad = False if self.agent_config.action.use_experience_mean_action or self.agent_config.action.fix_std else True

                # actor_param.append({'params': self.log_std})

                # if not self.agent_config.action.fix_std and not self.agent_config.action.use_experience_mean_action:
                #     actor_param.append({'params': self.log_std})
                # else:
                #     tmp_std = nn.Parameter(
                #         # self.agent_config.off_policy_config.init_log_coff * torch.ones(1, self.agent_config.off_policy_config.action_dim), requires_grad=False
                #         -0 * torch.ones(1, self.agent_config.off_policy_config.action_dim), requires_grad=False
                #     ).cuda()
                #
                #     actor_param.append({'params': tmp_std})

        elif mode == "critic":
            self.ac_config = self.agent_config.critic_nn
            self.n_modal = self.ac_config.n_modal

            if self.agent_config.policy_type == "sac":
                self.n_modal += 1


            self.critic_perception_model = AEPerceptionModel(agent_cfg=self.agent_config, use_dropout=use_dropout)

            # layers = [nn.Linear(self.ac_config.action_dim, self.ac_config.embed_size)]
            # layers.append(nn.Tanh())
            # layers.append(nn.Linear(self.ac_config.embed_size, self.ac_config.embed_size))
            # self.embed_action = nn.Sequential(*layers)

            self.embed_action = nn.Sequential(
                ActionNormalizer(self.action_bias, self.action_scale),
                nn.Linear(self.ac_config.action_dim, self.ac_config.embed_size),
                nn.LeakyReLU(0.1),
                nn.Linear(self.ac_config.embed_size, self.ac_config.embed_size),
                nn.LeakyReLU(0.1),
                nn.Linear(self.ac_config.embed_size, self.ac_config.embed_size),

                nn.Linear(128, 32 * 25 * 25) if agent_config.critic_nn.use_2d_feature else nn.Sequential(),
                nn.Unflatten(1, (32, 25, 25)) if agent_config.critic_nn.use_2d_feature else nn.Sequential(),
            )



        else:
            raise NotImplementedError

        if self.agent_config.actor_nn.use_trajectory_planner:
            self.planning_model = GRUTrajectoryDecoder()
        else:
            if self.agent_config.actor_nn.use_2d_feature:


                if mode == "actor":
                    feature_num = (self.agent_config.actor_nn.use_occ +
                                   self.agent_config.actor_nn.use_psd +
                                   self.agent_config.actor_nn.use_target_map +
                                   self.agent_config.actor_nn.use_bev)
                elif mode == "critic" and self.agent_config.policy_type == "sac":
                    feature_num = (self.agent_config.critic_nn.use_occ +
                                   self.agent_config.critic_nn.use_psd +
                                   self.agent_config.critic_nn.use_target_map +
                                   1) # 加入动作维度
                else:
                    raise NotImplementedError

                self.planning_model = PlanningModel(
                    hidden_dim=self.ac_config.embed_size,
                    output_dim=self.ac_config.output_size,
                    feature_num=feature_num,
                    mode=self.mode,
                    predict_obs_std=predict_obs_std
                )
            else:
                self.planning_model = PlanningModelTr(
                    dim=self.ac_config.embed_size,
                    depth=self.ac_config.attention.depth,
                    heads=self.ac_config.attention.heads,
                    dim_head=self.ac_config.attention.dim_head,
                    mlp_dim=self.ac_config.attention.mlp_dim,
                    n_features=self.n_modal,
                    hidden_dim=self.ac_config.attention.hidden_dim,
                    output_dim=self.ac_config.output_size,
                    mode=self.mode,
                    predict_obs_std=predict_obs_std
                )

        self.init_weights()


    def init_weights(self):
        def init_module_weights(state_dict, start_gain=1.0, last_gain=1.0):
            total = len(state_dict)
            for i, (name, param) in enumerate(state_dict.items()):
                gain = start_gain
                if name.endswith("weight") and len(param.shape) > 1:
                    if total > 2 and i >= total - 2:
                        gain = last_gain
                    nn.init.orthogonal_(param, gain=gain)
                elif name.endswith("weight"):
                    nn.init.uniform_(param, a=-0.01, b=0.01)
                elif name.endswith("bias"):
                    nn.init.constant_(param, 0)

        init_module_weights(self.planning_model.state_dict(), start_gain=1.0, last_gain=0.01)
        if self.mode == "critic":
            init_module_weights(self.critic_perception_model.state_dict())
            init_module_weights(self.embed_action.state_dict())
        elif self.mode == "actor":
            init_module_weights(self.perception_model.state_dict())
            init_module_weights(self.target_selector_model.state_dict())


    def feature_fuse(self, predict_occ_feature, predict_psd_feature, predict_target_feature, predict_bev_feature=None):
        features = []
        if self.ac_config.use_bev and self.mode == "actor":
            # bev_feature = self.bev_feature_encoder(predict_bev_feature).squeeze(2).squeeze(2)
            # features.extend([bev_feature.unsqueeze(1)])
            features.extend([predict_bev_feature])

        if self.ac_config.use_occ:
            # features.extend([predict_occ_feature.unsqueeze(1)])
            features.extend([predict_occ_feature])


        if self.ac_config.use_psd:
            # features.extend([predict_psd_feature.unsqueeze(1)])
            features.extend([predict_psd_feature])


        if self.ac_config.use_target_map:
            # features.extend([predict_target_feature.unsqueeze(1)])
            features.extend([predict_target_feature])


        return features

    def forward(self, x:dict, use_disturb=True):

        if self.mode == "actor":
            perception_basic_info = self.perception_model(x)

            enc_only = getattr(
                self.agent_config.actor_nn, "actor_perception_encoder_only_forward", False
            )
            if enc_only and not self.agent_config.actor_nn.use_2d_feature:
                raise ValueError(
                    "actor_perception_encoder_only_forward requires actor_nn.use_2d_feature=True"
                )

            # target_input_gt_tag = "target_input_torch_image"
            # predict_target_feature, reconstruction_select_input, reconstruction_target_map = self.target_selector_model(predict_psd_feature, x[target_input_gt_tag])

            # random_pixel = int(self.agent_config.target_random_range / self.agent_config.bev.bev_resolution)
            # target_disturb = self.apply_random_affine_perturbation(x["target_gt"],
            #                                                        max_translate=random_pixel,
            #                                                        max_rotate_deg=self.agent_config.target_random_degree) if use_disturb else x["target_gt"]
            if self.agent_config.actor_nn.use_2d_feature:
                target_info = self.target_selector_model(
                    perception_basic_info["psd_encoder_feature"],
                    x["target_disturb"],
                    encoder_only=enc_only,
                )
            else:
                target_info = self.target_selector_model(
                    perception_basic_info["psd_decoder_map"],
                    x["target_disturb"],
                    encoder_only=enc_only,
                )

            # features = self.actor_feature_fuse(pred_bev_feature, predict_occ_feature, predict_psd_feature, predict_target_feature)
            features = self.feature_fuse(perception_basic_info["occ_encoder_feature"],
                                         perception_basic_info["psd_encoder_feature"],
                                         target_info["target_encoder_feature"],
                                         predict_bev_feature=perception_basic_info["bev_encoder_feature"])

            perception_info = {
                "occ_decoder_map": perception_basic_info["occ_decoder_map"],
                "psd_decoder_map": perception_basic_info["psd_decoder_map"],
                "target_decoder_map": target_info["target_decoder_map"],
            }

        elif self.mode == "critic":

            # encoder_occ_feature, encoder_psd_feature, encoder_target_feature, encoder_occ_near_feature, occ_map, psd_map, reconstruction_target_map, occ_near_map = self.critic_perception_model(x)
            ae_perception_info = self.critic_perception_model(x)

            # features = self.critic_feature_fuse(encoder_occ_feature, encoder_psd_feature, encoder_target_feature,
            #                                     encoder_occ_near_feature)

            features = self.feature_fuse(ae_perception_info["occ_encoder_feature"],
                                         ae_perception_info["psd_encoder_feature"],
                                         ae_perception_info["target_encoder_feature"])

            if self.agent_config.policy_type == "sac":
                feature_action = self.embed_action(x['action'])
                if not self.agent_config.critic_nn.use_2d_feature:
                    feature_action = feature_action.unsqueeze(1)
                features.append(feature_action)

            perception_info = {
                "occ_decoder_map": ae_perception_info["occ_decoder_map"],
                "psd_decoder_map": ae_perception_info["psd_decoder_map"],
                "target_decoder_map": ae_perception_info["target_decoder_map"],
            }

        else:
            raise NotImplementedError

        embed = cat(features, dim=1)

        out = self.planning_model(embed)

        if self.mode == "critic":
            out = out[0]

        return out, perception_info


    def get_actor_action(self, obs: np.ndarray, action: np.ndarray = None, use_rsample: bool=False, use_mean_action: bool=False, norm_action: bool=True):
        assert self.mode == "actor"
        
        action_policy, perception_info = self(obs)
        return self._get_gaussian_action(action_policy, action, use_rsample, use_mean_action, norm_action, perception_info)
    
    def _get_gaussian_action(self, action_policy, action, use_rsample, use_mean_action, norm_action, perception_info):
        """传统高斯分布动作生成（保留原有方法）"""
        # mean = nn.Tanh()(action_policy[0])
        mean = action_policy[0]

        if not self.agent_config.off_policy_config.predict_obs_std:
            log_std = self.log_std.expand_as(mean)
        else:
            log_std = nn.Tanh()(action_policy[1])
            log_std = self.agent_config.off_policy_config.log_std_min + 0.5 * (
                    self.agent_config.off_policy_config.log_std_max - self.agent_config.off_policy_config.log_std_min) * (
                              log_std + 1)  # From SpinUp / Denis Yarats

        std = torch.exp(log_std)
        action_dist = torch.distributions.Normal(mean, std)

        if action is None:
            if not use_mean_action:
                action = action_dist.rsample() if use_rsample else action_dist.sample()
            else:
                action = action_dist.mean

            action_tanh = torch.tanh(action)

            log_prob = action_dist.log_prob(action)

            # tttt: 检查assert
            assert log_prob.dim() == 2, "log_prob shape should be [B, action_dim]"
            assert log_prob.shape == action_tanh.shape

            log_prob_scaled = log_prob - torch.log(self.action_scale * (1 - action_tanh.pow(2)) + 1e-6)
            # log_prob_scaled = log_prob - torch.log(self.action_scale + 1e-6)

            action_scaled = action_tanh * self.action_scale + self.action_bias
            mean_scaled = torch.tanh(mean) * self.action_scale + self.action_bias
        else:
            log_prob = action_dist.log_prob(action)
            assert log_prob.dim() == 2, "log_prob shape should be [B, action_dim]"

            if norm_action:
                log_prob_scaled = log_prob - torch.log(self.action_scale + 1e-6)
                action_scaled = action * self.action_scale + self.action_bias
            else:
                log_prob_scaled = log_prob
                action_scaled = action

            mean_scaled = action_scaled


        # action_dim-wise independent Normal
        log_prob_scaled = log_prob_scaled.sum(1, keepdim=True)

        entropy = action_dist.entropy().sum(1, keepdim=True)

        return action_scaled, log_prob_scaled, entropy, mean_scaled, perception_info
