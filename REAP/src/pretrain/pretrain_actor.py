import os.path
from collections import OrderedDict

import tqdm

import sys
from PIL import Image
import pytorch_lightning as pl

import torch
import torchvision

from torch.utils.data import DataLoader

from src.reap_utils.freespace_utils import FreeSpaceBase

sys.path.append("..")
from src.model.perception.perception_actor import PerceptionModel, TargetSelectorModel
from src.model.utils.loss import OCCLoss, PSDLoss, PSDSelectLoss, AutoEncoderLoss, ActionLoss, FreeSpaceBoxLoss, TrajPointLoss
from src.reap_utils.camera_utils import CameraInfoParser, get_torch_intrinsics_or_extrinsics, get_normalized_torch_image
from src.model.planning.planning_actor_critic import PlanningModel
from torch import cat
from src.reap_utils.io_utils import ListFileHandler
from src.reap_utils.action_utils import action_norm
from src.reap_utils.vehicle_utils import get_ego_image_utils

from src.model.planning.planning_trajectory import GRUTrajectoryDecoder

from src.reap_utils.camera_utils import ProcessImage

from src.config.configs import PretrainConfig

import torch.nn as nn

import numpy as np

import torch
import numpy as np
from scipy.ndimage import label

import torch
import torch.nn.functional as F
import math
import random


# def revise(img, selected_point):
#     batch_size = img.shape[0]
#     img_size = img.shape[2]
#
#
#     revise_list = []
#     for i in range(batch_size):
#         raw_x, raw_y = img_size * selected_point[i].cpu().numpy()
#         im = (255 * img[i].squeeze().cpu().numpy()).astype(np.uint8)
#
#         _, img_binary = cv2.threshold(im, 240, 255, cv2.THRESH_BINARY_INV)
#         num_labels, labels = cv2.connectedComponents(img_binary)
#
#         target_region = labels[int(raw_y), int(raw_x)]
#
#         mask_img = np.zeros_like(im)
#         if target_region != 0:
#             mask_img[labels == target_region] = 255
#         else:
#             mask_img[:] = 0
#
#         output_img = im.copy()
#         output_img[mask_img == 0] = 255
#
#         revise_list.append(output_img)
#
#     return torch.tensor(revise_list).unsqueeze(1)



class ActorPretrainStrategyModule(pl.LightningModule):
    def __init__(self, pretrained_cfg: PretrainConfig):
        super(ActorPretrainStrategyModule, self).__init__()
        self.save_hyperparameters()

        self.pretrained_cfg = pretrained_cfg

        use_dropout = self.pretrained_cfg.param.pretrain_use_dropout

        self.perception_model = PerceptionModel(agent_cfg=self.pretrained_cfg.agent, use_dropout=use_dropout)

        if self.pretrained_cfg.param.pretrain_use_target:
            self.target_selector_model = TargetSelectorModel(bev_cfg=pretrained_cfg.agent.bev, use_dropout=use_dropout)

        # self.bev_feature_encoder = nn.Sequential(
        #     nn.AdaptiveAvgPool2d((1, 1)),
        #     nn.Tanh()
        # )


        self.occ_loss_function = OCCLoss()
        self.psd_loss_function = PSDLoss()
        self.psd_select_loss_function = PSDSelectLoss()
        # self.target_input_reconstruction_function = AutoEncoderLoss()
        # self.occ_loss_near_field_function = OCCLoss()




        if self.pretrained_cfg.param.pretrain_use_action:
            feature_num = self.agent_config.actor_nn.use_occ + self.agent_config.actor_nn.use_psd + self.agent_config.actor_nn.use_target_map + self.agent_config.actor_nn.use_bev

            self.planning_model = PlanningModel(
                hidden_dim=self.pretrained_cfg.agent.actor_nn.embed_size,
                output_dim=self.pretrained_cfg.agent.actor_nn.output_size,
                feature_num = feature_num,
                predict_obs_std=self.pretrained_cfg.agent.off_policy_config.predict_obs_std
            )


            # self.planning_model = MLPActionPredictor(
            #         input_dim=128,
            #         n_features=4,
            #         hidden_dim=128,
            #         output_dim=2
            # )

            # self.planning_model = GaussianPolicyMLP(
            #     input_dim=128,
            #     n_features=4,
            #     hidden_dim=128,
            #     action_dim=2
            # )


            self.action_loss_function = ActionLoss()
            # self.action_loss_function = GaussianNLLLoss()

        if self.pretrained_cfg.param.pretrain_use_trajectory:
            self.planning_model = GRUTrajectoryDecoder()

            self.traj_point_loss_function = TrajPointLoss()


        if self.pretrained_cfg.agent.actor_nn.use_history_action:
            layers = [nn.Linear(self.pretrained_cfg.agent.actor_nn.action_dim * self.pretrained_cfg.agent.actor_nn.history_action_num, 128)]
            layers.append(nn.Tanh())
            layers.append(nn.Linear(128, 128))
            self.history_action_embed = nn.Sequential(*layers)


    def load_pretrained_model(self, checkpoint_path: str = None, require_grad=True) -> None:
        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            print("Can't find checkpoint path: {}".format(checkpoint_path))
            return

        actor_checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.perception_model, "perception_model",
                        actor_checkpoint, require_grad=require_grad)

        if self.pretrained_cfg.param.pretrain_use_target:
            self.load_model(self.target_selector_model, "target_selector_model",
                            actor_checkpoint, require_grad=require_grad)

        # self.load_model(self.planning_model, "planning_model",
        #                                       actor_checkpoint, require_grad=require_grad)


    def load_model(self, model: nn.Module, model_name, checkpoint = None, checkpoint_path: str = None, require_grad=True) -> bool:
        load_flag = False

        if checkpoint is None:
            if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Can't find checkpoint path: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model_state_dict = OrderedDict(
            [(k.replace('{}.'.format(model_name), ''), v) for k, v in checkpoint['state_dict'].items() if
             k.find(model_name) != -1])


        if len(model_state_dict) > 0:
            load_flag = True

        if load_flag:
            model.load_state_dict(model_state_dict, strict=False)

            for params in model.parameters():
                if params.requires_grad:
                    params.requires_grad = require_grad

        return load_flag


    def feature_fuse(self, predict_occ_feature, predict_psd_feature, predict_target_feature, predict_bev_feature=None):
        features = []
        if  self.pretrained_cfg.agent.actor_nn.use_bev:
            # features.extend([bev_feature.unsqueeze(1)])
            features.extend([predict_bev_feature])

        if  self.pretrained_cfg.agent.actor_nn.use_occ:
            # features.extend([predict_occ_feature.unsqueeze(1)])
            features.extend([predict_occ_feature])


        if  self.pretrained_cfg.agent.actor_nn.use_psd:
            # features.extend([predict_psd_feature.unsqueeze(1)])
            features.extend([predict_psd_feature])


        if  self.pretrained_cfg.agent.actor_nn.use_target_map:
            # features.extend([predict_target_feature.unsqueeze(1)])
            features.extend([predict_target_feature])


        return features

    def training_step(self, batch, batch_idx):
        loss_dict = {}
        perception_basic_info = self.perception_model(batch)

        # random_coor = torch.rand(self.pretrained_cfg.batch_size, 2).cuda()
        # random_coor = self._get_coordinate(batch)
        # select_point_map = self._generate_gaussian_heatmap(random_coor, batch["psd_2d"].shape[2]).cuda()
        # target_slot_predict = self.target_selector_model(perception_basic_info["psd_decoder_map"], select_point_map)

        perception_info = {
            "occ_decoder_map": perception_basic_info["occ_decoder_map"],
            "psd_decoder_map": perception_basic_info["psd_decoder_map"],
        }

        loss_dict.update({
            "train_occ_loss": self.occ_loss_function(perception_info["occ_decoder_map"], batch["occ_2d"]),
            "train_psd_loss": self.psd_loss_function(perception_info["psd_decoder_map"], batch["psd_2d"])
        })


        if self.pretrained_cfg.param.pretrain_use_target:
            target_info = self.target_selector_model(perception_basic_info["psd_encoder_feature"], batch["target_disturb"])

            perception_info["target_decoder_map"] = target_info["target_decoder_map"]
            loss_dict.update({
                "train_psd_select_loss": self.psd_select_loss_function(perception_info["target_decoder_map"], batch["target_2d"]),
                # "target_input_reconstruction_loss": target_input_reconstruction_loss,
                # "train_occ_near_loss": occ_near_field_loss
            })


            history_action_feature = None
            if self.pretrained_cfg.agent.actor_nn.use_history_action:
                history_action_feature = self.history_action_embed(batch["last_actions"]).squeeze()


            if self.pretrained_cfg.param.pretrain_use_action:
                features = self.feature_fuse(perception_basic_info["occ_encoder_feature"],
                                             perception_basic_info["psd_encoder_feature"],
                                             target_info["target_encoder_feature"],
                                             predict_bev_feature=perception_basic_info["bev_encoder_feature"])
                embed = cat(features, dim=1)

                predicted_actions, std = self.planning_model(embed)

                predicted_actions = predicted_actions.unsqueeze(1)

                loss_dict.update({
                    "train_action_loss":  self.action_loss_function(predicted_actions, batch["actions"])
                })

            if self.pretrained_cfg.param.pretrain_use_trajectory:
                features = self.feature_fuse(perception_basic_info["occ_encoder_feature"],
                                             perception_basic_info["psd_encoder_feature"],
                                             target_info["target_encoder_feature"],
                                             predict_bev_feature=perception_basic_info["bev_encoder_feature"])
                embed = cat(features, dim=1)

                predicted_trajectory = self.planning_model(embed)

                loss_dict.update({
                    "train_action_loss":  self.traj_point_loss_function(predicted_trajectory, batch["trajectory"])
                })

                print()


        train_loss = 0
        for key, value in loss_dict.items():
            train_loss += value
        loss_dict.update({"train_loss": train_loss})

        # train_loss = occ_loss + psd_loss + psd_select_loss + target_input_reconstruction_loss + occ_near_field_loss


        # loss_dict["train_loss"] = train_loss


        self.log_dict(loss_dict)

        return train_loss

    def validation_step(self, batch, batch_idx):
        # val_loss_dict = {}
        # pred_bev_feature, pred_depth, predict_occ_feature, predict_psd_feature, predict_occ_map, predict_psd_map, predicted_free_space_box, predict_occ_near_field_feature, occ_map_near_field = self.perception_model(batch)
        #
        # # random_coor = self._get_coordinate(batch)
        # # select_point_map = self._generate_gaussian_heatmap(random_coor, batch["psd_2d"].shape[2]).cuda()
        # # target_slot_predict = self.target_selector_model(predict_psd_map, select_point_map)
        #
        # select_point_map = batch["target_input_2d"]
        #
        #
        # history_action_feature = None
        # if self.pretrained_cfg.agent.actor_nn.use_history_action:
        #     history_action_feature = self.history_action_embed(batch["last_actions"]).squeeze()
        #
        #
        # predict_target_feature, reconstruction_select_input, target_slot_predict = self.target_selector_model(predict_psd_feature, select_point_map)
        #
        # if self.pretrained_cfg.param.pretrain_use_action:
        #     fuse_feature = self.feature_fuse(pred_bev_feature, predict_occ_feature, predict_psd_feature, predict_occ_near_field_feature, predict_target_feature, history_action_feature)
        #     predicted_mean_and_std = self.planning_model(fuse_feature)
        #     predicted_actions = nn.Tanh()(predicted_mean_and_std[0])
        #
        #     predicted_actions = predicted_actions[..., :2 * self.pretrained_cfg.agent.action_nums]
        #
        #     predicted_actions = predicted_actions.unsqueeze(1)
        #
        # # target_slot_gt = revise(batch["psd_2d"], random_coor).cuda() / 255
        # target_slot_gt = batch["target_2d"]
        # occ_loss = self.occ_loss_function(predict_occ_map, batch["occ_2d"])
        # psd_loss = self.psd_loss_function(predict_psd_map, batch["psd_2d"])
        # psd_select_loss = self.psd_select_loss_function(target_slot_predict, target_slot_gt)
        # target_input_reconstruction_loss = self.target_input_reconstruction_function(reconstruction_select_input, select_point_map)
        #
        # val_loss_dict.update({
        #     "val_occ_loss": occ_loss,
        #     "val_psd_loss": psd_loss,
        #     "val_psd_select_loss": psd_select_loss,
        #     "val_target_input_reconstruction_loss": target_input_reconstruction_loss})
        #
        # val_loss = occ_loss + psd_loss + psd_select_loss + target_input_reconstruction_loss
        #
        # occ_near_field_loss = self.occ_loss_near_field_function(occ_map_near_field, batch["occ_2d_near"])
        # val_loss += occ_near_field_loss
        # val_loss_dict.update({"val_occ_near_loss": occ_near_field_loss})
        #
        # if self.pretrained_cfg.param.pretrain_use_action:
        #     val_action_loss = self.action_loss_function(predicted_actions, batch["actions"])
        #     val_loss = val_loss + val_action_loss
        #     val_loss_dict["val_action_loss"] = val_action_loss
        #
        # if self.pretrained_cfg.agent.actor_nn.use_freespace:
        #     free_space_box_loss = self.free_space_box_loss_function(predicted_free_space_box, batch["free_space_box"])
        #     val_loss = val_loss + free_space_box_loss
        #     val_loss_dict["val_free_space_box_loss"] = free_space_box_loss
        #
        #
        # val_loss_dict["val_loss"] = val_loss
        #
        #
        #
        # self.log_dict(val_loss_dict)

        val_loss_dict = {}
        perception_basic_info = self.perception_model(batch)

        # random_coor = torch.rand(self.pretrained_cfg.batch_size, 2).cuda()
        # random_coor = self._get_coordinate(batch)
        # select_point_map = self._generate_gaussian_heatmap(random_coor, batch["psd_2d"].shape[2]).cuda()
        # target_slot_predict = self.target_selector_model(predict_psd_map, select_point_map)

        perception_info = {
            "occ_decoder_map": perception_basic_info["occ_decoder_map"],
            "psd_decoder_map": perception_basic_info["psd_decoder_map"],
        }

        val_loss_dict.update({
            "val_occ_loss": self.occ_loss_function(perception_info["occ_decoder_map"], batch["occ_2d"]),
            "val_psd_loss": self.psd_loss_function(perception_info["psd_decoder_map"], batch["psd_2d"])
        })

        if self.pretrained_cfg.param.pretrain_use_target:
            if self.pretrained_cfg.agent.actor_nn.use_2d_feature:
                target_info = self.target_selector_model(perception_basic_info["psd_encoder_feature"], batch["target_disturb"])
            else:
                target_info = self.target_selector_model(perception_basic_info["psd_decoder_map"], batch["target_disturb"])


            perception_info["target_decoder_map"] = target_info["target_decoder_map"]
            val_loss_dict.update({
                "val_psd_select_loss": self.psd_select_loss_function(perception_info["target_decoder_map"], batch["target_2d"]),
                # "target_input_reconstruction_loss": target_input_reconstruction_loss,
                # "val_occ_near_loss": occ_near_field_loss
            })

            history_action_feature = None
            if self.pretrained_cfg.agent.actor_nn.use_history_action:
                history_action_feature = self.history_action_embed(batch["last_actions"]).squeeze()

            if self.pretrained_cfg.param.pretrain_use_action:
                features = self.feature_fuse(perception_basic_info["occ_encoder_feature"],
                                             perception_basic_info["psd_encoder_feature"],
                                             target_info["target_encoder_feature"],
                                             predict_bev_feature=perception_basic_info["bev_encoder_feature"])
                predicted_actions, std = self.planning_model(features)

                predicted_actions = predicted_actions.unsqueeze(1)

                val_loss_dict.update({
                    "val_action_loss": self.action_loss_function(predicted_actions, batch["actions"])
                })

        val_loss = 0
        for key, value in val_loss_dict.items():
            val_loss += value
        val_loss_dict.update({"val_loss": val_loss})


        # if self.pretrained_cfg.agent.actor_nn.use_freespace:
        #     free_space_box_loss = self.free_space_box_loss_function(predicted_free_space_box, batch["free_space_box"])
        #     val_loss = val_loss + free_space_box_loss
        #     loss_dict["val_free_space_box_loss"] = free_space_box_loss

        self.log_dict(val_loss_dict)

        return val_loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=self.pretrained_cfg.param.pretrained_learning_rate,
                                     weight_decay=self.pretrained_cfg.param.pretrained_weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.pretrained_cfg.param.pretrained_epoch)
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def _get_coordinate(self, batch):
        random_coor_li = []
        batch_size = batch["psd_2d"].shape[0]
        image_size = batch["psd_2d"].shape[2]
        for index in range(batch_size):
            indices = torch.where(batch["psd_2d"][index].squeeze() < max(min(index / (0.7 * batch_size), 1.0), 0.05))
            if indices[0].size(0) > 0:
                random_idx = torch.randint(0, indices[0].size(0), (1,)).item()
                tmp_coor = torch.tensor([indices[1][random_idx], indices[0][random_idx]])
            else:
                tmp_coor = torch.floor(torch.rand(1, 2) * image_size).int().squeeze()
                print("Random sample!")
            random_coor_li.append(tmp_coor)
        random_coor = (torch.stack(random_coor_li) / image_size).cuda()
        return random_coor


class ActorPretrainDataModule(torch.utils.data.Dataset):
    def __init__(self, pretrained_cfg: PretrainConfig, is_train):
        super(ActorPretrainDataModule, self).__init__()

        self.pretrained_cfg = pretrained_cfg

        self.root_dir = self.pretrained_cfg.pretrained_data_dir
        self.is_train = is_train
        self.images_tag = self.pretrained_cfg.param.camera_list

        self.intrinsic = {}
        self.extrinsic = {}
        self.images = {}
        for image_tag in self.images_tag:
            self.images[image_tag] = []
        self.occ_2d = []
        self.psd_2d = []
        # self.target_2d = []
        # self.target_input_2d = []

        if self.pretrained_cfg.agent.actor_nn.use_freespace:
            self.free_space_box = []
            self.free_space_box_loss_function = FreeSpaceBase(self.pretrained_cfg.agent.bev.freespace_range)


        self.occ_2d_near_field = []


        if self.pretrained_cfg.param.pretrain_use_action:
            # self.last_actions = []
            self.actions = []


        self.task_index_list = []
        self.create_gt_data()

    def __len__(self):
        return len(self.images[self.images_tag[0]])

    def __getitem__(self, index):
        images, intrinsics, extrinsics = self.process_camera(index)
        occ_2d = torchvision.transforms.ToTensor()(self.process_occ_2d(index))
        occ_2d = occ_2d.long()

        if self.pretrained_cfg.agent.actor_nn.use_near_field_occ:
            occ_2d_near = torchvision.transforms.ToTensor()(self.process_occ_2d_near_field(index))
            occ_2d_near = occ_2d_near.long()

            ego_image_near_field = 2 * (1 - (torch.tensor(get_ego_image_utils(vehicle_cfg=self.pretrained_cfg.agent.vehicle,
                                                                              bev_image_size=self.pretrained_cfg.agent.bev.bev_image_size_near,
                                                                              bev_resolution=self.pretrained_cfg.agent.bev.bev_resolution_near)[..., 0]).unsqueeze(0) / 255.0))

            occ_2d_near_with_ego = torch.maximum(occ_2d_near, ego_image_near_field)

            occ_2d_near_with_ego = occ_2d_near_with_ego.long()

        psd_2d = self.process_psd_2d(index)
        if psd_2d:
            psd_2d = torchvision.transforms.ToTensor()(psd_2d)
        # psd_2d = psd_2d.long()

        if self.pretrained_cfg.param.pretrain_use_target:
            target_2d = self.mask_random_heatmap(psd_2d)

            target_2d_disturb = self.apply_random_affine_perturbation(target_2d)

            # pass
            # target_2d = self.process_target_2d(index)
            # if target_2d:
            #     target_2d = torchvision.transforms.ToTensor()(target_2d)

            # target_input_2d = self.process_target_input_2d(index)
            # if target_input_2d:
            #     target_input_2d = torchvision.transforms.ToTensor()(target_input_2d)

            if self.pretrained_cfg.param.pretrain_use_action:
                actions, last_actions = self.process_action(index)
                actions = torch.tensor(actions).float()
                last_actions = torch.tensor(last_actions).float()

        # if self.pretrained_cfg.agent.actor_nn.use_freespace:
        #     freespace_box = self.process_free_sapce_box(index)
        #     freespace_box = torch.tensor(freespace_box).float()

        data = {}
        keys = ['img_e2e', 'extrinsics', 'intrinsics', 'occ_2d', 'psd_2d']

        for key in keys:
            data[key] = []
        data['img_e2e'] = images
        data['intrinsics'] = intrinsics
        data['extrinsics'] = extrinsics
        data['occ_2d'] = occ_2d
        data['psd_2d'] = psd_2d
        # data["occ_2d_near"] = occ_2d_near_with_ego

        if self.pretrained_cfg.param.pretrain_use_target:
            data['target_2d'] = target_2d
            data['target_disturb'] = target_2d_disturb

            if self.pretrained_cfg.param.pretrain_use_action:
                data["actions"] = actions
                data["last_actions"] = last_actions

        # if self.pretrained_cfg.agent.actor_nn.use_freespace:
        #     data["free_space_box"] = freespace_box

        return data

    def apply_random_affine_perturbation(self, tensor_img, max_translate=8, max_rotate_deg=10):
        """
        对输入图像 tensor 添加随机旋转和平移扰动（仿射变换），保持输出大小一致

        Args:
            tensor_img: torch.Tensor, shape = [1, H, W], 值域 [0, 1]
            max_translate: int, 最大平移像素数（上下左右）
            max_rotate_deg: float, 最大旋转角度（单位：度）

        Returns:
            torch.Tensor: 同样大小的扰动后图像
        """
        _, H, W = tensor_img.shape
        device = tensor_img.device

        # === Step 1: 生成随机平移 & 旋转参数 ===
        tx = random.uniform(-max_translate, max_translate) / (W / 2)  # x 方向平移，归一化到 [-1, 1]
        ty = random.uniform(-max_translate, max_translate) / (H / 2)  # y 方向平移，归一化到 [-1, 1]
        theta = math.radians(random.uniform(-max_rotate_deg, max_rotate_deg))  # 弧度制

        # === Step 2: 构造仿射变换矩阵 ===
        affine_matrix = torch.tensor([
            [math.cos(theta), -math.sin(theta), tx],
            [math.sin(theta), math.cos(theta), ty]
        ], dtype=torch.float32, device=device).unsqueeze(0)  # [1, 2, 3]

        # === Step 3: 生成采样网格 ===
        grid = F.affine_grid(affine_matrix, size=tensor_img.unsqueeze(0).size(), align_corners=False)

        # === Step 4: 执行采样 ===
        warped = F.grid_sample(tensor_img.unsqueeze(0), grid, mode='bilinear', padding_mode='border',
                               align_corners=False)

        return warped.squeeze(0)

    def mask_random_heatmap(self, tensor_img, threshold=0.15):
        """
        从输入 tensor 图像中随机保留一个 heatmap，其它区域变为白色（值为1）

        Args:
            tensor_img: torch.Tensor, shape = [1, H, W]
            threshold: float, 用于分离 heatmap 的阈值（值小于 1-threshold 视为 heatmap 区域）

        Returns:
            masked_tensor: torch.Tensor, shape = [1, H, W]
        """

        # Step 1: 转为 numpy
        img_np = tensor_img.squeeze(0).cpu().numpy()  # shape: [H, W]

        # Step 2: 创建掩码（heatmap 区域值应小于 1）
        mask = img_np < (1.0 - threshold)

        # Step 3: 连通域分析
        labeled_mask, num_features = label(mask)

        if num_features == 0:
            return torch.from_numpy(np.ones_like(img_np)).unsqueeze(0).float()

        # Step 4: 随机选择一个 heatmap 区域
        selected_label = np.random.randint(1, num_features + 1)
        selected_region_mask = (labeled_mask == selected_label)

        # Step 5: 构建输出图像：未选中区域设为 1（白），选中区域保留原值
        output_np = np.ones_like(img_np)  # 初始化为全白
        output_np[selected_region_mask] = img_np[selected_region_mask]  # 仅保留选中区域的原始值

        # Step 6: 转为 tensor
        masked_tensor = torch.from_numpy(output_np).unsqueeze(0).float()

        return masked_tensor

    def create_gt_data(self):
        all_tasks = self.get_all_tasks()

        for task_index, task_path in tqdm.tqdm(enumerate(all_tasks)):  # task iteration
            image_info_obj = CameraInfoParser(task_path, "camera_para_four.json")
            self.intrinsic[task_index] = image_info_obj.intrinsic
            self.extrinsic[task_index] = image_info_obj.extrinsic

            files_1 = os.listdir(os.path.join(task_path, "occ"))
            files_2 = os.listdir(os.path.join(task_path, "CAM_FRONT"))
            files = [item for item in files_1 if item if files_2]
            files.sort()
            for file in files:
                self.task_index_list.append(task_index)
                self.occ_2d.append(os.path.join(task_path, "occ", file))
                self.psd_2d.append(os.path.join(task_path, "psd", file))


                if self.pretrained_cfg.param.pretrain_use_target:
                    # self.target_2d.append(os.path.join(task_path, "target", file))
                    # self.target_input_2d.append(os.path.join(task_path, "target_input", file))

                    if self.pretrained_cfg.param.pretrain_use_action:
                        file_index_tag = file.split(".")[0]
                        self.actions.append(os.path.join(task_path, "actions", file_index_tag + ".txt"))

                        # if file_index_tag == "00000":
                        #     self.last_actions.append(None)
                        # else:
                        #     self.last_actions.append(os.path.join(task_path, "actions", f"{int(file_index_tag) - 1:05d}" + ".txt"))


                # if self.pretrained_cfg.agent.actor_nn.use_freespace:
                #     self.free_space_box.append(os.path.join(task_path, "free_space_box", file.split(".")[0] + ".txt"))
                #
                # if self.pretrained_cfg.agent.actor_nn.use_near_field_occ:
                #     self.occ_2d_near_field.append(os.path.join(task_path, "occ_near", file))

                for image_tag in self.images_tag:
                    images_filename = os.path.join(task_path, image_tag, file)
                    self.images[image_tag].append(images_filename)

        self.format_transform()

    def process_camera(self, index):
        process_width, process_height = (int(self.pretrained_cfg.agent.bev.input_pv_size[0]),
                                         int(self.pretrained_cfg.agent.bev.input_pv_size[1]))
        images, intrinsics, extrinsics = [], [], []
        for image_tag in self.images_tag:
            image_path_list = self.images[image_tag]
            image_obj = ProcessImage(self.load_pil_image(image_path_list[index]),
                                     self.intrinsic[self.task_index_list[index]][image_tag],
                                     self.extrinsic[self.task_index_list[index]][image_tag],
                                     target_size=(process_width, process_height),
                                     use_domain_adaptation=True)
            image_obj.resize_pil_image()
            images.append(get_normalized_torch_image(image_obj.resize_img))
            intrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.resize_intrinsics))
            extrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.extrinsics))
        images = torch.cat(images, dim=0)
        intrinsics = torch.cat(intrinsics, dim=0)
        extrinsics = torch.cat(extrinsics, dim=0)

        return images, intrinsics, extrinsics

    def process_occ_2d(self, index):
        # TODO: 有些mode是1，有些是L,注意统一
        return self.load_pil_image(self.occ_2d[index], mode='1')

    def process_occ_2d_near_field(self, index):
        return self.load_pil_image(self.occ_2d_near_field[index], mode='1')

    def process_psd_2d(self, index):
        if self.psd_2d[index] == b'':
            return None
        return self.load_pil_image(self.psd_2d[index], mode='L')
        # return self.load_pil_image(self.psd_2d[index])

    # def process_target_2d(self, index):
    #     if self.psd_2d[index] == b'':
    #         return None
    #
    #     return self.load_pil_image(self.target_2d[index], mode='L')

    # def process_target_input_2d(self, index):
    #     if self.target_input_2d[index] == b'':
    #         return None
    #     return self.load_pil_image(self.target_input_2d[index], mode='L')

    def process_action(self, index):
        if self.actions[index] == b'':
            return None
        action_obj = ListFileHandler(self.actions[index])
        action_list = action_obj.load_list_from_file()

        action_norm_list = action_norm(np.array(action_list), self.pretrained_cfg.agent.action.action_space)

        action_index = int(str(self.actions[index]).split("/")[-1].split(".")[0])


        index_list = [item if item >= 0 else None for item in list(range(action_index - self.pretrained_cfg.agent.actor_nn.history_action_num, action_index))]

        last_action_norm_list = []
        for index_item in index_list:
            if index_item is None:
                last_action_norm = action_norm(np.array([0.0, 0.0]), self.pretrained_cfg.agent.action.action_space)
            else:
                last_action_obj = ListFileHandler(self.actions[action_index - 1])
                last_action_list = last_action_obj.load_list_from_file()
                last_action_norm = action_norm(np.array(last_action_list), self.pretrained_cfg.agent.action.action_space)

            last_action_norm_list.append(last_action_norm)

        last_action_norm_list = np.hstack([arr for arr in last_action_norm_list if arr.ndim == 2 and arr.shape[0] == 1])

        return action_norm_list, last_action_norm_list

    def process_free_sapce_box(self, index):
        if self.free_space_box[index] == b'':
            return None
        free_space_box_obj = ListFileHandler(self.free_space_box[index])
        free_space_box_list = free_space_box_obj.load_list_from_file()
        free_space_box_norm_list = self.free_space_box_loss_function.free_space_norm(np.array(free_space_box_list))

        return free_space_box_norm_list

    def get_all_tasks(self):
        all_tasks = []
        train_data_dir = os.path.join(self.root_dir, "train")
        val_data_dir = os.path.join(self.root_dir, "val")
        data_dir = train_data_dir if self.is_train == 1 else val_data_dir
        for scene_item in os.listdir(data_dir):
            scene_path = os.path.join(data_dir, scene_item)
            all_tasks.append(scene_path)
        return all_tasks

    def format_transform(self):
        for image_tag in self.images_tag:
            self.images[image_tag] = np.array(self.images[image_tag]).astype(np.string_)
        self.task_index_list = np.array(self.task_index_list).astype(np.uint16)
        self.occ_2d = np.array(self.occ_2d).astype(np.string_)

        self.psd_2d = np.array(self.psd_2d).astype(np.string_)

        # if self.pretrained_cfg.param.pretrain_use_target:
        #     self.target_2d = np.array(self.target_2d).astype(np.string_)
        #     self.target_input_2d = np.array(self.target_input_2d).astype(np.string_)

        if self.pretrained_cfg.param.pretrain_use_action:
            self.actions = np.array(self.actions).astype(np.string_)

        # self.occ_2d_near_field = np.array(self.occ_2d_near_field).astype(np.string_)

    def load_pil_image(self, image_path, mode='RGB'):
        # print(image_path)
        return Image.open(image_path).convert(mode)

