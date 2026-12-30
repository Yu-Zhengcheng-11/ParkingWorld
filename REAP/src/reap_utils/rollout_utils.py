import numpy as np
import torch

class PPORolloutBuffer:
    def __init__(self, buffer_size, device="cuda"):
        self.buffer_size = buffer_size
        self.device = device
        self.reset()

    def reset(self):
        self.obs_dict = {
            "img_e2e": [],
            "intrinsics": [],
            "extrinsics": [],
            "occ_2d": [],
            "psd_2d": [],
            "target_gt": [],
            "target_disturb": [],
        }
        self.actions = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.log_probs = []
        self.advantages = []
        self.returns = []
        self.rs_action = []

    def add(self, obs, action, reward, done, value, log_prob, rs_action):
        for key in self.obs_dict:
            self.obs_dict[key].append(obs[key])

        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.rs_action.append(rs_action)

    def is_full(self):
        return len(self.actions) == self.buffer_size

    def __len__(self):
        if not self.actions:
            return 0
        return len(self.actions)

    def compute_returns_and_advantages(self, last_value, gamma=0.99, lam=0.95):
        self.values.append(last_value)
        gae = 0
        self.advantages = []
        self.returns = []
        for step in reversed(range(len(self.rewards))):
            if self.dones[step]:
                next_non_terminal = 0.0 # 每一个eposide末尾要清空GAE
                next_value = 0.0
            else:
                next_non_terminal = 1.0
                next_value = self.values[step + 1]

            delta = self.rewards[step] + gamma * next_value * next_non_terminal - self.values[step]
            gae = delta + gamma * lam * next_non_terminal * gae
            self.advantages.insert(0, gae)
            self.returns.insert(0, gae + self.values[step])

        # Convert to tensors
        self.advantages = torch.tensor(self.advantages, dtype=torch.float32, device=self.device)
        self.returns = torch.tensor(self.returns, dtype=torch.float32, device=self.device)

    def get(self, batch_size):
        n = len(self.rewards)
        indices = np.arange(n)
        np.random.shuffle(indices)
        for start in range(0, n, batch_size):
            end = start + batch_size
            mb_inds = indices[start:end]

            mb_obs = {
                key: torch.concat([self.obs_dict[key][i] for i in mb_inds]).to(self.device)
                for key in self.obs_dict
            }

            mb_actions = torch.tensor(np.array([self.actions[i] for i in mb_inds]), dtype=torch.float32, device=self.device)
            mb_values = torch.concat([self.values[i] for i in mb_inds]).to(self.device)
            mb_log_probs = torch.concat([self.log_probs[i] for i in mb_inds]).to(self.device)
            mb_rs_action = torch.tensor(np.array([self.rs_action[i] for i in mb_inds]), dtype=torch.bool, device=self.device)
            mb_returns = self.returns[mb_inds].unsqueeze(1).to(self.device)
            mb_advantages = self.advantages[mb_inds].unsqueeze(1).to(self.device)

            yield mb_obs, mb_actions, mb_values, mb_log_probs, mb_returns, mb_advantages, mb_rs_action
