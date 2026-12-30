from copy import deepcopy

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


from src.agent.rl_agent.base_agent import (
    OffPolicyAgent,
    ActorPerceptionLoss,
    CriticPerceptionLoss,
    critic_aux_loss_to_float,
    safe_load_torch_state_dict,
)
from src.model.e2e import E2EModel


from src.config.configs import AgentConfig


class TD3ActorAdapter(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=False):
        super().__init__()
        self.agent_cfg = agent_cfg
        self.actor_net = E2EModel(self.agent_cfg, mode="actor", use_dropout=use_dropout,
                                  predict_obs_std=self.agent_cfg.off_policy_config.predict_obs_std)

    def forward(self, obs: dict):
        return self.actor_net(obs)

    def get_td3_action(self, obs: np.ndarray, action: np.ndarray = None, use_rsample: bool=False, use_mean_action: bool=False):
        action_scaled, log_prob_scaled, entropy, mean_scaled, perception_info = self.actor_net.get_actor_action(obs, action, use_rsample, use_mean_action)
        return mean_scaled, log_prob_scaled, perception_info


class TD3CriticAdapter(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=False):
        super().__init__()
        self.agent_cfg = agent_cfg
        self.critic_net = E2EModel(self.agent_cfg, mode="critic", use_dropout=use_dropout)

    def forward(self, state: dict, action: torch.Tensor):
        return self.get_q_value(state, action)

    def get_q_value(self, state: dict, action: torch.Tensor):
        state_action = state
        state_action['action'] = action
        x, critic_perception_info = self.critic_net(state_action)
        return x, critic_perception_info

class TD3CAgent(OffPolicyAgent):
    def __init__(
            self, agent_cfg: AgentConfig, use_dropout: bool = False
    ) -> None:

        super().__init__(agent_cfg)

        self.actor_freeze_para = []

        self.use_dropout = use_dropout

        self._init_network()

        self.actor_perception_loss_obj = ActorPerceptionLoss(agent_cfg=self.agent_cfg)

        self.critic1_perception_loss_obj = CriticPerceptionLoss(agent_cfg=self.agent_cfg)
        self.critic2_perception_loss_obj = CriticPerceptionLoss(agent_cfg=self.agent_cfg)

    def unfreeze_model(self):
        for params in self.actor_freeze_para:
            params.requires_grad = True
        self.actor_freeze_para = []
        # print("Perception is free!")

    def freeze_model(self):
        if self.actor_freeze_para:
            return

        for params in self.td3_actor.parameters():
            if params.requires_grad:
                self.actor_freeze_para.append(params)
                params.requires_grad = False

    def _init_network(self):
        #################### actor net
        self.td3_actor = TD3ActorAdapter(self.agent_cfg, use_dropout=self.use_dropout).to(self.device)
        self.td3_actor_target = deepcopy(self.td3_actor)
        self.actor_optimizer = torch.optim.Adam(self.td3_actor.parameters(), self.agent_cfg.off_policy_config.lr_actor)

        #################### critic net
        self.td3_critic1 = TD3CriticAdapter(self.agent_cfg).to(self.device)
        self.td3_critic_target1 = deepcopy(self.td3_critic1)
        self.critic_optimizer1 = torch.optim.Adam(self.td3_critic1.parameters(), self.agent_cfg.off_policy_config.lr_critic)

        if getattr(self.agent_cfg.critic_nn, "freeze_critic_perception", False):
            for p in self.td3_critic1.critic_net.critic_perception_model.parameters():
                p.requires_grad = False
            self.critic_optimizer1 = torch.optim.Adam(
                [p for p in self.td3_critic1.parameters() if p.requires_grad],
                self.agent_cfg.off_policy_config.lr_critic,
            )

        #################### checklist
        self.check_list = [  # (name, item, save_state_dict)
            ("td3_actor", self.td3_actor, 1),
            ("td3_actor_target", self.td3_actor_target, 1),
            ("td3_critic1", self.td3_critic1, 1),
            ("td3_critic_target1", self.td3_critic_target1, 1),
            ("actor_optimizer", self.actor_optimizer, 1),
            ("critic_optimizer1", self.critic_optimizer1, 1),

        ]

    def get_rl_action(self, obs: np.ndarray, action: np.ndarray = None, use_mean_action: bool = False, add_action_disturb: bool=False):
        observation = deepcopy(obs)
        observation = self.obs2tensor(observation)
        with torch.no_grad():
            action, log_prob_scaled, perception_info = self.td3_actor.get_td3_action(observation, action, use_rsample=True, use_mean_action=use_mean_action)

            # 动作加扰动
            if add_action_disturb:
                action += torch.normal(0, self.td3_actor.actor_net.action_scale * self.agent_cfg.off_policy_config.exploration_noise)
                action = action.detach().cpu().numpy().clip(self.agent_cfg.action.action_space.low, self.agent_cfg.action.action_space.high).flatten()
            else:
                action = action.detach().cpu().numpy()

        return action, log_prob_scaled, perception_info



    def update(self, batches=None):
        loss_dict = {}

        #####################################采样策略
        if batches is None:
            batches = self.get_batches()

        batches_reorganize = self.reorganize_batch(batches)

        #############################Critic Loss####################################
        critic_loss_dict = self.update_critic(batches_reorganize)
        loss_dict.update(critic_loss_dict)

        ############################# Actor Loss####################################

        actor_loss_dict, log_prob = self.update_actor(batches_reorganize)
        loss_dict.update(actor_loss_dict)
        self.soft_update(self.td3_actor_target, self.td3_actor)

        ############################# soft update target networks ####################################
        self.soft_update(self.td3_critic_target1, self.td3_critic1)

        self.tiktok += 1
        return loss_dict

    def update_critic(self, batches_reorganize):
        loss_dict = {}

        state_batch, action_batch, reward_batch, done_batch, next_state_batch = batches_reorganize

        # soft Q loss
        with torch.no_grad():


            next_action_batch, next_log_prob, _ = self.td3_actor.get_td3_action(next_state_batch, use_rsample=True)

            next_q1_target, _ = self.td3_critic_target1(next_state_batch, next_action_batch)

            q_target = reward_batch + (1 - done_batch) * self.agent_cfg.off_policy_config.gamma * next_q1_target

        current_q1, critic_perception_info1 = self.td3_critic1.get_q_value(state_batch, action_batch)

        q1_loss = F.mse_loss(current_q1, q_target.detach())

        if torch.isnan(q1_loss).any():
            print("Critic出现NaN值！")

        perception_critic1_loss_dict = self.critic1_perception_loss_obj.get_loss_dict(critic_perception_info1, state_batch)

        total_critic_1 = q1_loss + self.agent_cfg.off_policy_config.critic_perception_weight * perception_critic1_loss_dict["perception_critic"]

        loss_dict.update({
            "critic_q_loss_ret": q1_loss.detach().cpu().numpy(),
            "critic_occ_loss_ret": critic_aux_loss_to_float(perception_critic1_loss_dict["occ_loss_critic"]),
            "critic_psd_loss_ret": critic_aux_loss_to_float(perception_critic1_loss_dict["psd_loss_critic"]),
            "critic_target_loss_ret": critic_aux_loss_to_float(perception_critic1_loss_dict["target_loss_critic"]),
            "critic_total_loss_ret": total_critic_1.detach().cpu().numpy()
            # "critic_occ_near_loss_ret": perception_critic1_loss_dict["occ_near_loss_critic"].detach().cpu().numpy()

        })

        # update the critic networks
        self.critic_optimizer1.zero_grad()
        total_critic_1.backward()
        if self.agent_cfg.off_policy_config.add_critic_grad_clip:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.td3_critic1.parameters(), 5.0)
            # print(f"Critic1 grad norm: {grad_norm:.4f}")
        self.critic_optimizer1.step()


        return loss_dict

    def update_actor(self, batches_reorganize):
        loss_dict = {}

        state_batch, action_batch, reward_batch, done_batch, next_state_batch = batches_reorganize

        # freeze critic network
        for params in self.td3_critic1.parameters():
            params.requires_grad = False

        action_, log_prob, perception_info = self.td3_actor.get_td3_action(state_batch, use_rsample=True)

        # if self.check_freeze_actor():
        #     self.freeze_model()
        # else:
        #     self.unfreeze_model()

        ##############################################
        use_rl_action_loss = torch.any(state_batch["rs_action"] == False).item()
        use_rs_action_loss = torch.any(state_batch["rs_action"] == True).item()

        rl_cnt, rl_actor_loss = 0, torch.tensor([0], device="cuda")
        if use_rl_action_loss:
            rl_mask = ~state_batch["rs_action"]
            rl_cnt = torch.count_nonzero(rl_mask).item()
            # with torch.no_grad():
            q1_value, _ = self.td3_critic1.get_q_value(state_batch, action_)
            rl_actor_loss =  -q1_value[rl_mask].mean()

        rs_cnt, rs_actor_loss = 0, torch.tensor([0], device="cuda")

        if use_rs_action_loss:
            rs_mask = state_batch["rs_action"]
            rs_cnt = torch.count_nonzero(rs_mask).item()

            rs_actor_loss = ((action_[rs_mask] - action_batch[rs_mask]) ** 2).mean()
        actor_loss = (rl_cnt * rl_actor_loss + rs_cnt * rs_actor_loss) / (rl_cnt + rs_cnt)



        # with torch.no_grad():
        #     q1_value, _ = self.td3_critic1.get_q_value(state_batch, action_)
        # actor_loss = (self.alpha * log_prob - torch.min(q1_value, q2_value)).mean()

        perception_pred = {
            "occ_pred": perception_info["occ_decoder_map"],
            "psd_pred": perception_info["psd_decoder_map"],
            "target_pred": perception_info["target_decoder_map"],
        }
        perception_loss_dict = self.actor_perception_loss_obj.get_loss(perception_pred, state_batch)

        actor_total_loss = actor_loss + self.agent_cfg.off_policy_config.actor_perception_weight * perception_loss_dict["perception_actor"]

        self.actor_optimizer.zero_grad()
        actor_total_loss.backward()

        if self.agent_cfg.off_policy_config.add_actor_grad_clip:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.td3_actor.parameters(), 1.0)
            # print(f"Actor grad norm: {grad_norm:.4f}")

        self.actor_optimizer.step()

        loss_dict.update({
            "actor_rl_loss_ret": rl_actor_loss.detach().cpu().numpy() if (rl_actor_loss != 0).item() else None,
            "actor_rs_loss_ret": rs_actor_loss.detach().cpu().numpy() if (rs_actor_loss != 0).item() else None,
            "actor_occ_loss_ret": perception_loss_dict["occ_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_occ else None,
            "actor_psd_loss_ret": perception_loss_dict["psd_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_psd else None,
            "actor_target_map_loss_ret": perception_loss_dict["target_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_target_map else None,
            "actor_total_loss_ret": actor_total_loss.detach().cpu().numpy()
        })


        for params in self.td3_critic1.parameters():
            params.requires_grad = True

        return loss_dict, log_prob

    def save(self, path: str = None) -> None:
        checkpoint = dict()
        for name, item, save_state_dict in self.check_list:
            checkpoint[name] = item.state_dict() if save_state_dict else item
        torch.save(checkpoint, path)

    def load(self, path: str = None) -> None:
        def _load_tensor(target_tensor, value):
            target_tensor.data.copy_(value.to(target_tensor.device))
            target_tensor.requires_grad = True

        # def _load_config(v):
        #     if str(type(v)).find("td3Config") != -1:
        #         return self.agent_cfg
        #     self.agent_cfg = v

        checkpoint = torch.load(path, map_location=self.device)

        for index, (name, item, save_state_dict) in enumerate(self.check_list):
            if save_state_dict:
                if not self.agent_cfg.use_special_load:
                    safe_load_torch_state_dict(item, checkpoint[name], name)
                else:
                    if name == "td3_actor":
                        item.load_state_dict(checkpoint[name], strict=False)
                    elif name == "actor_optimizer":
                        pass
                    else:
                        safe_load_torch_state_dict(item, checkpoint[name], name)


        print("Load E2E Model!")


    def check_e2e(self):

        check_nets = {
            self.td3_actor,
            self.td3_actor_target,
            self.td3_critic1,
            self.td3_critic_target1,
        }

        print("Fixed Parameters: ")
        for check_net in check_nets:
            for name, params in check_net.named_parameters():
                if not params.requires_grad:
                    print(name)

        print("========================================")

    def load_pretrained_critic_model(self, checkpoint_path: str = None, require_grad=True) -> None:

        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            return

        critic_checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.td3_critic1.critic_net.critic_perception_model, "perception_model",
                        critic_checkpoint, require_grad=require_grad)
        self.load_model(self.td3_critic_target1.critic_net.critic_perception_model, "perception_model",
                        critic_checkpoint, require_grad=require_grad)


    def load_pretrained_actor_model(self, checkpoint_path: str = None, require_grad=True) -> None:
        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            print("Can't find checkpoint path: {}".format(checkpoint_path))
            return

        actor_checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.td3_actor.actor_net.perception_model, "perception_model",
                        actor_checkpoint, require_grad=require_grad)
        self.load_model(self.td3_actor.actor_net.target_selector_model, "target_selector_model",
                        actor_checkpoint, require_grad=require_grad)
        self.load_model(self.td3_actor.actor_net.planning_model, "planning_model",
                                              actor_checkpoint, require_grad=require_grad)

        self.load_model(self.td3_actor_target.actor_net.perception_model, "perception_model",
                        actor_checkpoint, require_grad=require_grad)
        self.load_model(self.td3_actor_target.actor_net.target_selector_model, "target_selector_model",
                        actor_checkpoint, require_grad=require_grad)
        self.load_model(self.td3_actor_target.actor_net.planning_model, "planning_model",
                                              actor_checkpoint, require_grad=require_grad)