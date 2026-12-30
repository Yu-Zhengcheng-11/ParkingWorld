# import sys
#
# sys.path.append("..")
# sys.path.append(".")
#
# from src.agent.parking_agent import ParkingAgent
# from src.agent.rs_planner.rs_planner import RsPlanner
#
# from src.interface.data_interface import DataInterface
#
# import os
# import cv2
#
# from src.reap_utils.camera_utils import CameraInfoParser, CamParaDisturb
# from src.reap_utils.io_utils import ListFileHandler
# from src.interface.interaction_interface import InteractionManager
#
# from src.train.scheduler import CaseManager
# from src.env.env import Environment
# from src.agent.rl_agent.sac_agent import SACAgent
# from src.reap_utils.vehicle_utils import Status
#
# from src.config.configs import PretrainConfig
#
# import json
#
# import numpy as np
# import torch
#
# class CaseManagerWrap:
#     def __init__(self, pretrain_cfg, sample_tag, fix_epoch_size=2000):
#         self.case_obj = CaseManager(pretrain_cfg)
#
#         self.sample_tag = sample_tag
#
#         if self.sample_tag == "fix_num":
#             self.epoch_size = fix_epoch_size
#         elif self.sample_tag == "iteration":
#             self.epoch_size = self.case_obj.category_case_num
#         else:
#             raise print("Don't have this mode.")
#
#     def get_case(self, eposide_index=-1):
#         if self.sample_tag == "fix_num":
#             global_case_id, scene_id, start_id, target_id = self.case_obj.choose()
#         else:
#             global_case_id = eposide_index
#             scene_id, start_id, target_id = self.case_obj.get_case(global_case_id)
#         return scene_id, start_id, target_id
#
#
# class DatasetSave:
#     def __init__(self, dataset_name, camera_info, generate_tag):
#         self.camera_info = camera_info
#         self.dataset_name = dataset_name
#         self.generate_tag = generate_tag
#         self.dataset_contents = []
#
#
#     def add_item(self, item):
#         self.dataset_contents.append(item)
#
#     def save(self, root_dir, reverse_time=False):
#         save_dir = os.path.join(root_dir, self.dataset_name)
#         os.makedirs(save_dir, exist_ok=True)
#
#         self.save_camera_info(save_dir)
#
#         if reverse_time:
#            self.dataset_contents = self.reverse_dataset()
#
#         for index, images_item in enumerate(self.dataset_contents):
#             self.save_contents(save_dir, index, images_item)
#
#     def reverse_dataset(self):
#         reverse_contents = self.dataset_contents[::-1]
#
#         for index in range(len(reverse_contents) - 1):
#             reverse_contents[index]["actions"] = [reverse_contents[index + 1]["actions"][0], -reverse_contents[index + 1]["actions"][1]]
#         reverse_contents[len(reverse_contents) - 1]["actions"] = [0.0, 0.0]
#         return reverse_contents
#
#     def save_contents(self, save_dir, index, images_item):
#         filename = "{}".format(str(index).zfill(5))
#         for item in self.generate_tag:
#             sub_dir = os.path.join(save_dir, item)
#             os.makedirs(sub_dir, exist_ok=True)
#             if item == "actions" or item == "free_space_box":
#                 list_obj = ListFileHandler(os.path.join(sub_dir, "{}.txt".format(filename)))
#                 list_obj.save_list_to_file(images_item[item])
#                 continue
#             cv2.imwrite(os.path.join(sub_dir, "{}.png".format(filename)), images_item[item])
#
#
#     def save_camera_info(self, save_dir):
#         output_file = os.path.join(save_dir, "camera_para.json")
#         with open(output_file, 'w') as f:
#             json.dump(self.camera_info, f, indent=4)
#
# class DatasetGenerator:
#     def __init__(self, pretrained_cfg: PretrainConfig, dataset_generator_config):
#         self.pretrained_cfg = pretrained_cfg
#
#         self.dataset_dir_tag = dataset_generator_config["dataset_dir_tag"]
#         self.sample_tag = dataset_generator_config["sample_tag"]
#         self.fix_epoch_size = dataset_generator_config["fix_epoch_size"]
#         self.checkpoint_path = dataset_generator_config["checkpoint_path"]
#         self.record_actions = dataset_generator_config["record_actions"]
#         self.rs_enable_frame_freq = dataset_generator_config["rs_enable_frame_freq"]
#         self.collision_early_finish = dataset_generator_config["collision_early_finish"]
#         self.refuse_sample = dataset_generator_config["refuse_sample"]
#         self.parking_mode = dataset_generator_config["parking_mode"]
#         self.reverse_time = dataset_generator_config["reverse_time"]
#
#         if self.parking_mode != "agent":
#             self.refuse_sample = True
#
#         if self.parking_mode == "replay":
#             self.replay_dir = dataset_generator_config["replay_dir"]
#
#         self.set_random_seed(self.pretrained_cfg.agent.seed)
#         self.surround_data_dir = os.path.join(self.pretrained_cfg.agent.parent_project_dir, self.dataset_dir_tag)
#
#         self.generate_tag = list(self.pretrained_cfg.param.camera_list) + ["occ", "occ_near", "psd", "target_input", "target", "free_space_box", "gt_free_space_map"]
#
#
#
#         if self.record_actions:
#             self.generate_tag += ["actions"]
#
#         data_interface_obj = DataInterface(agent_cfg=self.pretrained_cfg.agent)
#         self.env_obj = Environment(env_cfg=self.pretrained_cfg.env, bev_cfg=self.pretrained_cfg.agent.bev, data_interface_obj=data_interface_obj)
#         self.inter_obj = InteractionManager(vehicle_cfg=self.pretrained_cfg.agent.vehicle,
#                                             bev_cfg=self.pretrained_cfg.agent.bev, data_interface_obj=data_interface_obj)
#
#         self.case_manager_wrap = CaseManagerWrap(pretrained_cfg, self.sample_tag, self.fix_epoch_size)
#
#         if self.parking_mode == "agent":
#             rl_agent = SACAgent(self.pretrained_cfg.agent, use_dropout=False)
#             if self.checkpoint_path is not None and  self.checkpoint_path != "":
#                 rl_agent.load(self.checkpoint_path)
#
#
#             step_ratio = self.pretrained_cfg.env.action.step_length * self.pretrained_cfg.env.action.num_step * self.pretrained_cfg.env.action.valid_speed[1]
#             rs_planner = RsPlanner(step_ratio, self.pretrained_cfg.agent.reed_sheeps.rs_zuni)
#             self.parking_agent = ParkingAgent(rl_agent, rs_planner)
#
#         self.train_dir = os.path.join(self.surround_data_dir, "train")
#         self.val_dir = os.path.join(self.surround_data_dir, "val")
#         os.makedirs(self.train_dir, exist_ok=True)
#         os.makedirs(self.val_dir, exist_ok=True)
#
#         self.cam_para_disturb_obj = CamParaDisturb(os.path.join(self.pretrained_cfg.env.simulator.simulator_path, "render"),
#                                                    self.pretrained_cfg.param.ext_disturb_xy,
#                                                    self.pretrained_cfg.param.ext_disturb_z,
#                                                    self.pretrained_cfg.param.ext_disturb_angle,
#                                                    self.pretrained_cfg.param.intrinsics_scale)
#
#     def run(self):
#         if self.parking_mode != "replay":
#             for i in range(self.case_manager_wrap.epoch_size):
#                 print("Epoch size: ", self.case_manager_wrap.epoch_size, " Current index: ", i)
#                 if self.parking_mode == "agent":
#                     # 泊车代理复位
#                     self.parking_agent.reset(None)
#
#                 # 相机扰动
#                 self.env_obj.camera_info_obj = self.cam_para_disturb_obj.get_camera_info_obj()
#
#                 # 场景选取
#                 scene_id, start_id, target_id = self.case_manager_wrap.get_case(eposide_index=i)
#
#                 # 生成数据集
#                 self.generate_dataset(i, scene_id, start_id, target_id)
#         else:
#             self.replay("val")
#             self.replay("train")
#
#     def replay(self, sub_dir):
#         target_dir = os.path.join(self.surround_data_dir, sub_dir)
#         source_dir = os.path.join(self.replay_dir, sub_dir)
#
#         source_file_list = os.listdir(source_dir)
#         source_file_list = sorted(source_file_list, key=lambda x: int(x.split('_')[-4]))
#         for item in source_file_list:
#             dataset_item_dir = os.path.join(source_dir, item)
#
#             action_dir = os.path.join(dataset_item_dir, "actions")
#             action_file_list = os.listdir(action_dir)
#
#             if self.reverse_time:
#                 action_file_list = sorted(action_file_list, reverse=True)
#             else:
#                 action_file_list = sorted(action_file_list, reverse=False)
#             actions = []
#             for action_file in action_file_list:
#                 action_full_dir = os.path.join(action_dir, action_file)
#                 list_obj = ListFileHandler(action_full_dir)
#                 action = list_obj.load_list_from_file()
#                 if self.reverse_time:
#                     action[1] *= -1
#                 actions.append(action)
#
#             self.env_obj.camera_info_obj = CameraInfoParser(dataset_item_dir, "camera_para_four.json")
#             scene_id, start_id, target_id, replay_mode, cnt = self.get_id_from_filename(item)
#
#             self.generate_dataset(-1, scene_id, start_id, target_id, root_dir=target_dir, dir_name_with_cnt=item, replay_actions=actions)
#
#     def generate_dataset(self, eposide_index, scene_id, start_id, target_id, root_dir=None, dir_name_with_cnt=None, replay_actions=None):
#         obs = self.env_obj.reset(scene_id, start_id, target_id, reverse_time=self.reverse_time)
#
#         current_epoch_train_path, current_epoch_val_path, dir_name_with_cnt_candidate = self.get_target_dir(scene_id, start_id, target_id)
#
#         if dir_name_with_cnt is None:
#             dir_name_with_cnt = dir_name_with_cnt_candidate
#
#         if root_dir is None:
#             root_dir = self.train_dir if eposide_index % 10 != 0 else self.val_dir
#
#
#
#         dataset_save_obj = DatasetSave(dataset_name=dir_name_with_cnt,
#                                        camera_info=self.env_obj.camera_info_obj.camera_info,
#                                        generate_tag=self.generate_tag)
#
#
#         replay_action_index = 0
#         done = False
#         while not done:
#             quit_flag = False
#             if self.parking_mode == "agent":
#                 can_use_rs = self.use_rs(eposide_index)
#                 use_rs, use_random = False, False
#                 if can_use_rs:
#                     use_rs = can_use_rs
#                 else:
#                     if self.record_actions:
#                         use_random = False
#                     else:
#                         use_random = True
#
#                 if not self.record_actions:
#                     obs = None
#
#                 action, log_prob, action_source, perception_info = self.parking_agent.get_parking_action(obs, use_rs=use_rs, use_random_action=use_random)
#                 self.inter_obj.interaction(action, occ_head, psd_head, target_slot_pred, free_space_feature, occ_map_near_field, env_obj=self.env_obj)
#             else:
#                 self.inter_obj.interaction(env_obj=self.env_obj)
#                 if self.parking_mode == "human":
#                     ret = input("请输入方向盘转角和速度，用空格区分: ").split()
#                 elif self.parking_mode == "replay":
#                     if replay_action_index < len(replay_actions):
#                         ret = replay_actions[replay_action_index]
#                         replay_action_index += 1
#                     else:
#                         ret = ""
#                         quit_flag = True
#
#                 if len(ret) == 2:
#                     steer, speed = ret
#
#                     action = np.array([np.clip(float(steer), self.pretrained_cfg.env.action.valid_steer[0], self.pretrained_cfg.env.action.valid_steer[1]),
#                                        np.clip(float(speed), self.pretrained_cfg.env.action.valid_speed[0], self.pretrained_cfg.env.action.valid_speed[1])], dtype=np.float32)
#                     self.inter_obj.interaction(action=action, env_obj=self.env_obj)
#                 elif len(ret) < 2:
#                     quit_flag = True
#
#
#
#             if not quit_flag:
#                 # inputs
#                 separated_images_dict = self.inter_obj.data_interface_obj.get_separate_gs_images_dict(self.pretrained_cfg.param.camera_list)
#                 separated_images_dict["target_input"] = self.inter_obj.data_interface_obj.get_vis_input_target_heatmap()
#                 # supervised signals
#                 separated_images_dict["occ"] = self.inter_obj.data_interface_obj.get_vis_gt_occ_image()
#                 separated_images_dict["psd"] = self.inter_obj.data_interface_obj.get_vis_gt_psd_image()
#                 separated_images_dict["target"] = self.inter_obj.data_interface_obj.get_gt_target_image()
#                 separated_images_dict["actions"] = self.inter_obj.data_interface_obj.get_predicted_actions()
#
#                 separated_images_dict["free_space_box"] = self.inter_obj.data_interface_obj.get_free_space_box()
#                 separated_images_dict["gt_free_space_map"] = self.inter_obj.data_interface_obj.get_vis_gt_free_space_map()
#
#                 separated_images_dict["occ_near"] = self.inter_obj.data_interface_obj.get_vis_gt_occ_near_image()
#
#                 dataset_save_obj.add_item(separated_images_dict)
#
#             # TODO:
#             # 为什么RS成功的最后一个动作是错误的
#             # 网络训练时候需要把动作逆向归一化
#             # last dance
#
#             next_obs, reward, done, info = self.env_obj.step(action)
#             obs = next_obs
#
#             if self.parking_mode == "agent":
#                 self.parking_agent.set_planner_path(info['path_to_dest'])
#
#             if self.collision_early_finish and info["collision_rate_calculate_info"]:
#                 print("Collision!!!!!")
#
#             finish_condition_collision = (info["collision_rate_calculate_info"] and self.collision_early_finish) # 碰撞且允许碰撞早停
#
#
#             finish_condition_done = done
#             if finish_condition_done or finish_condition_collision or quit_flag:
#                 condition = (info['status'] == Status.ARRIVED and info["collision_rate_calculate_info"] == False) or \
#                             (not self.refuse_sample) or (info["collision_rate_calculate_info"] == False and quit_flag)
#                 if condition:
#                     dataset_save_obj.save(root_dir, reverse_time=self.reverse_time)
#                     print("Finish recording!")
#                 break
#
#
#     def get_id_from_filename(self, dataset_dir):
#         scene_name_p1, scene_name_p2, start_id, target_id, replay_mode, cnt= dataset_dir.split("_")
#         scene_name = "{}_{}".format(scene_name_p1, scene_name_p2)
#
#         scene_timestamps = [item[0] for item in self.env_obj.simulator_obj.scene_name_list]
#         scene_id = scene_timestamps.index(scene_name) if scene_name in scene_timestamps else None
#         assert scene_id is not None
#
#         return int(scene_id), int(start_id), int(target_id), replay_mode, int(cnt)
#
#     def get_target_dir(self, scene_id, start_id, target_id):
#         # 任务目录设置
#         scene_name = self.env_obj.simulator_obj.simulator_cfg.scene_name_list[scene_id][0]
#         dir_list = os.listdir(self.train_dir) + os.listdir(self.val_dir)
#         dir_name = "{}_{}_{}_{}".format(scene_name, start_id, target_id, self.parking_mode)
#         cnt_times = [item.find(dir_name) != -1 for item in dir_list]
#         cnt = int(np.sum(cnt_times))
#         dir_name_with_cnt = "{}_{}".format(dir_name, cnt)
#         current_epoch_train_path = os.path.join(self.train_dir, dir_name_with_cnt)
#         current_epoch_val_path = os.path.join(self.val_dir, dir_name_with_cnt)
#         # for item in self.generate_tag:
#         #     os.makedirs(os.path.join(current_epoch_train_path, item), exist_ok=True)
#         #     os.makedirs(os.path.join(current_epoch_val_path, item), exist_ok=True)
#         # self.env_obj.camera_info_obj.save_to_json(os.path.join(current_epoch_train_path, "camera_para.json"))
#         # self.env_obj.camera_info_obj.save_to_json(os.path.join(current_epoch_val_path, "camera_para.json"))
#
#         return current_epoch_train_path, current_epoch_val_path, dir_name_with_cnt
#
#     def use_rs(self, eposide_index):
#         rs_flag = (eposide_index % self.rs_enable_frame_freq == 0)
#         can_use_rs = not (self.parking_agent.planner is None or self.parking_agent.planner.route is None)
#         can_use_rs = can_use_rs and rs_flag
#         return can_use_rs
#
#     def set_random_seed(self, seed):
#         os.environ["EXPERIMENT_GLOBAL_SEED"] = str(seed)
#         self.pretrained_cfg.env.action.action_space.seed(seed)
#         np.random.seed(seed)
#         torch.manual_seed(seed)
#
#
# if __name__=="__main__":
#
#     pretrained_cfg = PretrainConfig()
#
#
#     dataset_generator_config = {
#         "dataset_dir_tag": "surround2bev_data_test",
#         "sample_tag": "iteration", # 使用固定数量采样（fix_num）还是遍历采样(iteration)
#         "fix_epoch_size": 300,
#         "checkpoint_path": pretrained_cfg.agent.agent_ckpt,
#         "record_actions": True,
#         "rs_enable_frame_freq": 1,
#         "collision_early_finish": False, # 碰撞早停
#         "refuse_sample": True, # 如果拒绝采样，则只保留成功的案例；否则所有案例都保存
#         "parking_mode": "human", # agent, human, replay
#         "replay_dir": "/path/to/ParkingWorld/surround2bev_data/stage3_pretrain",
#         "reverse_time": True # 是否逆转时间
#     }
#
#
#     dataset_generator_obj = DatasetGenerator(pretrained_cfg=pretrained_cfg, dataset_generator_config=dataset_generator_config)
#     dataset_generator_obj.run()
#
#
