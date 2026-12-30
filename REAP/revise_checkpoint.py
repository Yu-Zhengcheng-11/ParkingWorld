import torch
import sys
from collections import OrderedDict



old_checkpoint_path = "/path/to/ParkingWorld/HOPE_GS/log/exp/sac_20250509_222521/SAC_2999.pt"
new_checkpoint_path = "/path/to/ParkingWorld/HOPE_GS/log/exp/sac_20250509_222521/revise.pt"


# # 模块换了路径这样改
# sys.modules['src.model.agent'] = __import__('src.agent.rl_agent')
# sys.modules['src.model.agent.sac_agent'] = __import__('src.agent.rl_agent.sac_agent')


# 配置换了路径这样改
# import src
# from src.agent.rl_agent.sac_agent import SACConfig
# setattr(src, 'SACConfig', SACConfig)


# class DummySACConfig:
#     pass
#
#
#
# sys.modules['src.agent.rl_agent.sac_agent'].SACConfig = DummySACConfig


checkpoint = torch.load(old_checkpoint_path, map_location='cuda')
#
#
# # 模块换了名字这样改
# actor_net = checkpoint['actor_net']
# new_actor_net = OrderedDict()
#
# for key, value in actor_net.items():
#     key_li = key.split(".")
#     if key_li[0] == "net":
#         key_li[0] = "planning_model"
#         new_key = ".".join(key_li)
#         new_actor_net[new_key] = value
#     else:
#         new_actor_net[key] = value
# checkpoint['actor_net'] = new_actor_net
#
#
#
#
# critic_name_list = ['critic_net1', 'critic_net2', 'critic_target1', 'critic_target2']
#
# for critic_item in critic_name_list:
#     critic_net = checkpoint[critic_item]
#     new_critic_net = OrderedDict()
#     for key, value in critic_net.items():
#         key_li = key.split(".")
#         if key_li[1] == "net":
#             key_li[1] = "planning_model"
#             new_key = ".".join(key_li)
#             new_critic_net[new_key] = value
#         else:
#             new_critic_net[key] = value
#     checkpoint[critic_item] = new_critic_net
#

# 保存为新的 checkpoint
torch.save(checkpoint, new_checkpoint_path)