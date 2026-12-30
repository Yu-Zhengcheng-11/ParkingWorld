from copy import deepcopy

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


from src.agent.rl_agent.base_agent import (
    OnPolicyAgent,
    ActorPerceptionLoss,
    CriticPerceptionLoss,
    critic_aux_loss_to_float,
    safe_load_torch_state_dict,
)
from src.model.e2e import E2EModel

from src.config.configs import AgentConfig


class PPOActorAdapter(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=False):
        super().__init__()
        self.agent_cfg = agent_cfg
        self.actor_net = E2EModel(self.agent_cfg, mode="actor", use_dropout=use_dropout, predict_obs_std=self.agent_cfg.off_policy_config.predict_obs_std)

    def forward(self, obs: dict):
        return self.actor_net(obs)

    def get_ppo_action(self, obs: np.ndarray, action: np.ndarray = None, use_rsample: bool=False, use_mean_action: bool=False, norm_action: bool=True):
        return self.actor_net.get_actor_action(obs, action, use_rsample, use_mean_action, norm_action=norm_action)

class PPOCriticAdapter(nn.Module):
    def __init__(self, agent_cfg: AgentConfig, use_dropout=False):
        super().__init__()
        self.agent_cfg = agent_cfg
        self.critic_net = E2EModel(self.agent_cfg, mode="critic", use_dropout=use_dropout)

    def forward(self, state: dict):
        x, critic_perception_info = self.critic_net(state)
        return x, critic_perception_info

    def get_value(self, state: dict):
        state_action = state
        x, critic_perception_info = self.critic_net(state_action)
        return x, critic_perception_info

class PPOAgent(OnPolicyAgent):
    def __init__(
            self, agent_cfg: AgentConfig, use_dropout: bool = False
    ) -> None:

        super().__init__(agent_cfg)

        self.actor_freeze_para = []

        self.use_dropout = use_dropout

        self._init_network()

        self.actor_perception_loss_obj = ActorPerceptionLoss(agent_cfg=self.agent_cfg)

        self.critic_perception_loss_obj = CriticPerceptionLoss(agent_cfg=self.agent_cfg)


    def unfreeze_model(self):
        for params in self.actor_freeze_para:
            params.requires_grad = True
        self.actor_freeze_para = []
        # print("Perception is free!")


    def freeze_model(self, freeze_module=None, extra_list=None):
        if self.actor_freeze_para:
            return

        for name, params in self.actor_net.named_parameters():
            if freeze_module is not None and name.find(freeze_module) == -1:
                continue

            continue_flag = False
            for item in extra_list: # 排除列表，不冻结梯度
                if name.find(item) != -1:
                    continue_flag = True
                    break

            if continue_flag:
                continue

            if params.requires_grad:
                self.actor_freeze_para.append(params)
                params.requires_grad = False


    def _init_network(self):
        #################### actor net
        # actor net
        self.actor_net = PPOActorAdapter(self.agent_cfg, use_dropout=self.use_dropout).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor_net.parameters(), self.agent_cfg.off_policy_config.lr_actor)

        #################### critic net
        self.critic_net = PPOCriticAdapter(self.agent_cfg).to(self.device)
        self.critic_optimizer = torch.optim.Adam(self.critic_net.parameters(), self.agent_cfg.off_policy_config.lr_critic)

        if getattr(self.agent_cfg.critic_nn, "freeze_critic_perception", False):
            for p in self.critic_net.critic_net.critic_perception_model.parameters():
                p.requires_grad = False
            self.critic_optimizer = torch.optim.Adam(
                [p for p in self.critic_net.parameters() if p.requires_grad],
                self.agent_cfg.off_policy_config.lr_critic,
            )

        #################### checklist
        self.check_list = [  # (name, item, save_state_dict)
            ("actor_net", self.actor_net, 1),
            ("critic_net", self.critic_net, 1),
            ("actor_optimizer", self.actor_optimizer, 1),
            ("critic_optimizer", self.critic_optimizer, 1),
        ]

    def get_rl_action(self, obs: np.ndarray, action: np.ndarray = None, use_mean_action: bool = False, add_action_disturb: bool=False):
        observation = deepcopy(obs)
        observation = self.obs2tensor(observation)
        with torch.no_grad():
            sampled_action, log_prob_scaled, _, _, perception_info = self.actor_net.get_ppo_action(observation, action, use_rsample=False, use_mean_action=use_mean_action)

        sampled_action = sampled_action.detach().cpu().numpy().flatten()
        # log_prob_tanh = log_prob_tanh.detach().cpu().numpy().flatten()

        return sampled_action, log_prob_scaled, perception_info

    def get_value(self, obs: np.ndarray):
        observation = deepcopy(obs)
        observation = self.obs2tensor(observation)
        with torch.no_grad():
            value, perception_info = self.critic_net.get_value(observation)

        return value, perception_info

    def update(self, batches=None):
        loss_dict = {}

        if batches is None:
            batches = self.get_batches()

        #####################################采样策略
        # batches_reorganize = self.reorganize_batch(batches)

        #############################Critic Loss####################################
        critic_loss_dict = self.update_critic(batches)
        loss_dict.update(critic_loss_dict)

        ############################# Actor Loss####################################

        if not self.agent_cfg.off_policy_config.use_actor_time_delay or self.tiktok % self.agent_cfg.off_policy_config.actor_time_delay_freq == 0:
            actor_loss_dict, log_prob = self.update_actor(batches)
            loss_dict.update(actor_loss_dict)

        ############################# soft update target networks ####################################

        self.tiktok += 1
        return loss_dict

    def update_critic(self, batches_reorganize):
        loss_dict = {}

        state_batch, action_batch, values_batch, log_probs_batch, returns_batch, advantages_batch, rs_actions_batch = batches_reorganize

        new_value, critic_perception_info = self.critic_net(state_batch)

        state_val_loss = F.mse_loss(new_value, returns_batch.detach())


        # TODO: clip value
        # # Value loss
        # newvalue = newvalue.view(-1)
        # if args.clip_vloss:
        #     v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
        #     v_clipped = b_values[mb_inds] + torch.clamp(
        #         newvalue - b_values[mb_inds],
        #         -args.clip_coef,
        #         args.clip_coef,
        #     )
        #     v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
        #     v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
        #     v_loss = 0.5 * v_loss_max.mean()
        # else:
        #     v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

        perception_critic_loss_dict = self.critic_perception_loss_obj.get_loss_dict(critic_perception_info, state_batch)

        total_critic = state_val_loss + self.agent_cfg.off_policy_config.critic_perception_weight * perception_critic_loss_dict["perception_critic"]

        loss_dict.update({
            "critic_state_val_loss_ret": state_val_loss.detach().cpu().numpy(),
            "critic_occ_loss_ret": critic_aux_loss_to_float(perception_critic_loss_dict["occ_loss_critic"]),
            "critic_psd_loss_ret": critic_aux_loss_to_float(perception_critic_loss_dict["psd_loss_critic"]),
            "critic_target_loss_ret": critic_aux_loss_to_float(perception_critic_loss_dict["target_loss_critic"]),
            "critic_total_loss_ret": total_critic.detach().cpu().numpy(),
        })

        # update the critic networks
        self.critic_optimizer.zero_grad()
        total_critic.backward()
        if self.agent_cfg.off_policy_config.add_critic_grad_clip:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.critic_net.parameters(), 5.0)
            # print(f"Critic1 grad norm: {grad_norm:.4f}")
        self.critic_optimizer.step()


        return loss_dict

    def update_actor(self, batches_reorganize):
        loss_dict = {}

        state_batch, action_batch, values_batch, old_log_probs_batch, returns_batch, advantages_batch, rs_actions_batch = batches_reorganize
        state_batch["rs_action"] = rs_actions_batch

        # action_, new_log_probs_batch, entropy, _, perception_info = self.actor_net.get_ppo_action(state_batch, use_rsample=False)
        action_pred, new_log_probs_batch, entropy, _, perception_info = self.actor_net.get_ppo_action(state_batch, action=action_batch, use_rsample=False, norm_action=False)

        self.freeze_model(freeze_module="perception_model", extra_list=["bev_head"])



        # RL / RS mask
        rl_mask = ~state_batch["rs_action"]
        rs_mask = state_batch["rs_action"]

        rl_actor_loss = torch.tensor(0., device=self.device)
        rl_cnt = 0
        if rl_mask.any():
            rl_cnt = torch.count_nonzero(rl_mask).item()
            if self.agent_cfg.on_policy_config.norm_adv:
                adv_rl = advantages_batch[rl_mask]
                advantages_batch[rl_mask] = (adv_rl - adv_rl.mean()) / (adv_rl.std() + 1e-8)


            ratio = torch.exp(new_log_probs_batch[rl_mask] - old_log_probs_batch[rl_mask].detach())
            
            surr1 = ratio * advantages_batch[rl_mask]
            surr2 = torch.clamp(ratio, 1 - self.agent_cfg.on_policy_config.clip_eps,
                                1 + self.agent_cfg.on_policy_config.clip_eps) * advantages_batch[rl_mask]
            rl_actor_loss = -torch.min(surr1, surr2).mean()

        rs_actor_loss = torch.tensor(0., device=self.device)
        rs_cnt = 0
        if rs_mask.any():
            rs_cnt = torch.count_nonzero(rs_mask).item()
            rs_actor_loss = ((action_pred[rs_mask] - action_batch[rs_mask]) ** 2).mean()

        actor_loss = (rl_cnt * rl_actor_loss + rs_cnt * rs_actor_loss) / (rl_cnt + rs_cnt)

        entropy_loss = entropy.mean()

        actor_total_loss = actor_loss - self.agent_cfg.on_policy_config.ent_cof * entropy_loss

        # 感知多任务权重建议调小
        perception_pred = {
            "occ_pred": perception_info["occ_decoder_map"],
            "psd_pred": perception_info["psd_decoder_map"],
            "target_pred": perception_info["target_decoder_map"],
        }



        perception_loss_dict = self.actor_perception_loss_obj.get_loss(perception_pred, state_batch)
        actor_total_loss += self.agent_cfg.off_policy_config.actor_perception_weight * perception_loss_dict["perception_actor"]

        loss_dict.update({
            "actor_rl_loss_ret": rl_actor_loss.detach().cpu().numpy() if (rl_actor_loss != 0).item() else None,
            "actor_rs_loss_ret": rs_actor_loss.detach().cpu().numpy() if (rs_actor_loss != 0).item() else None,
            "entropy_loss_ret": entropy_loss.detach().cpu().numpy(),
            "actor_occ_loss_ret": perception_loss_dict["occ_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_occ else None,
            "actor_psd_loss_ret": perception_loss_dict["psd_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_psd else None,
            "actor_target_map_loss_ret": perception_loss_dict["target_loss"].detach().cpu().numpy() if self.agent_cfg.actor_nn.use_target_map else None,
            "actor_total_loss_ret": actor_total_loss.detach().cpu().numpy()
        })


        self.actor_optimizer.zero_grad()
        actor_total_loss.backward()
        if self.agent_cfg.off_policy_config.add_actor_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), 1.0)
        self.actor_optimizer.step()

        return loss_dict, new_log_probs_batch


    def save(self, path: str = None) -> None:
        checkpoint = dict()
        for name, item, save_state_dict in self.check_list:
            checkpoint[name] = item.state_dict() if save_state_dict else item
        torch.save(checkpoint, path)

    def load(self, path: str = None) -> None:
        def _load_tensor(target_tensor, value):
            target_tensor.data.copy_(value.to(target_tensor.device))
            target_tensor.requires_grad = True

        def _load_config(v):
            if str(type(v)).find("SACConfig") != -1:
                return self.agent_cfg
            self.agent_cfg = v

        checkpoint = torch.load(path, map_location=self.device)

        for index, (name, item, save_state_dict) in enumerate(self.check_list):
            if save_state_dict:
                if not self.agent_cfg.use_special_load:
                    safe_load_torch_state_dict(item, checkpoint[name], name)
                else:
                    if name == "actor_net":
                        item.load_state_dict(checkpoint[name], strict=False)
                    elif name == "actor_optimizer":
                        pass
                    else:
                        safe_load_torch_state_dict(item, checkpoint[name], name)


        print("Load E2E Model!")

    def load_pretrained_actor_model(self, checkpoint_path: str = None, require_grad=True) -> None:
        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            print("Can't find checkpoint path: {}".format(checkpoint_path))
            return

        actor_checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.actor_net.actor_net.perception_model, "perception_model",
                        actor_checkpoint, require_grad=require_grad)
        # TODO: tttt
        # self.load_model(self.sac_actor.actor_net.target_selector_model, "target_selector_model",
        #                 actor_checkpoint, require_grad=require_grad)

        self.load_model(self.actor_net.actor_net.planning_model, "planning_model",
                                              actor_checkpoint, require_grad=require_grad)

    def load_pretrained_critic_model(self, checkpoint_path: str = None, require_grad=True) -> None:

        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            return

        critic_checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.critic_net.critic_net.critic_perception_model, "perception_model",
                        critic_checkpoint, require_grad=require_grad)


    def check_e2e(self):

        check_nets = {
            self.actor_net,
            self.critic_net,
        }

        print("Fixed Parameters: ")
        for check_net in check_nets:
            for name, params in check_net.named_parameters():
                if not params.requires_grad:
                    print(name)
        print("========================================")

