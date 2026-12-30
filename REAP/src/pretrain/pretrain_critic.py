import os.path

import tqdm

import sys
from PIL import Image
import pytorch_lightning as pl

import torchvision

import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.append("..")
# from src.model.utils.model_config_utils import Configuration
from src.model.utils.loss import AutoEncoderLoss
from src.model.perception.perception_critic import AEPerceptionModel
from src.reap_utils.vehicle_utils import get_ego_image_utils

from src.config.configs import PretrainConfig

from scipy.ndimage import label

from collections import OrderedDict
import torch.nn as nn

class CriticPretrainStrategyModule(pl.LightningModule):
    def __init__(self, pretrained_cfg: PretrainConfig):
        super(CriticPretrainStrategyModule, self).__init__()
        self.save_hyperparameters()

        self.pretrained_cfg = pretrained_cfg

        use_dropout = self.pretrained_cfg.param.pretrain_use_dropout

        self.perception_model = AEPerceptionModel(agent_cfg=self.pretrained_cfg.agent, use_dropout=use_dropout)


        if self.pretrained_cfg.agent.actor_nn.use_target_map:
            self.target_loss_function = AutoEncoderLoss()
        if self.pretrained_cfg.agent.actor_nn.use_occ:
            self.occ_loss_function = AutoEncoderLoss()
            self.occ_near_field_loss_function = AutoEncoderLoss()
        if self.pretrained_cfg.agent.actor_nn.use_psd:
            self.psd_loss_function = AutoEncoderLoss()


    def load_pretrained_model(self, checkpoint_path: str = None, require_grad = True) -> None:
        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            print("Can't find checkpoint path: {}".format(checkpoint_path))
            return

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.load_model(self.perception_model, "perception_model", checkpoint, require_grad=require_grad)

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


    def training_step(self, batch, batch_idx):
        loss_dict = {}

        # encoder_occ_feature, encoder_psd_feature, encoder_target_feature, encoder_occ_near_feature, occ_map, psd_map, reconstruction_target_map, occ_near_map = self.perception_model(batch)

        train_perception_info = self.perception_model(batch)

        train_loss = 0
        if self.pretrained_cfg.agent.critic_nn.use_target_map:
            target_map_loss = self.target_loss_function(train_perception_info["target_decoder_map"], batch["target_gt"])
            loss_dict.update({"train_target_map_loss": target_map_loss})
            train_loss += target_map_loss

        if self.pretrained_cfg.agent.critic_nn.use_occ:
            occ_loss = self.occ_loss_function(train_perception_info["occ_decoder_map"], batch["occ_2d"])
            loss_dict.update({"train_occ_loss": occ_loss})
            train_loss += occ_loss

        if self.pretrained_cfg.agent.critic_nn.use_psd:
            psd_loss = self.psd_loss_function(train_perception_info["psd_decoder_map"], batch["psd_2d"])
            loss_dict.update({"train_psd_loss": psd_loss})
            train_loss += psd_loss


        loss_dict.update({"train_loss": train_loss})

        self.log_dict(loss_dict)

        return train_loss

    def validation_step(self, batch, batch_idx):
        val_loss_dict = {}

        val_perception_info = self.perception_model(batch)

        val_loss = 0
        if self.pretrained_cfg.agent.critic_nn.use_target_map:
            target_map_loss = self.target_loss_function(val_perception_info["target_decoder_map"], batch["target_gt"])
            val_loss_dict.update({"val_target_map_loss": target_map_loss})
            val_loss += target_map_loss

        if self.pretrained_cfg.agent.critic_nn.use_occ:
            occ_loss = self.occ_loss_function(val_perception_info["occ_decoder_map"], batch["occ_2d"])
            val_loss_dict.update({"val_occ_loss": occ_loss})
            val_loss += occ_loss

        if self.pretrained_cfg.agent.critic_nn.use_psd:
            psd_loss = self.psd_loss_function(val_perception_info["psd_decoder_map"], batch["psd_2d"])
            val_loss_dict.update({"val_psd_loss": psd_loss})
            val_loss += psd_loss


        val_loss_dict.update({"val_loss": val_loss})

        self.log_dict(val_loss_dict)

        return val_loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=self.pretrained_cfg.param.pretrained_learning_rate,
                                     weight_decay=self.pretrained_cfg.param.pretrained_weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.pretrained_cfg.param.pretrained_epoch)
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}



class CriticPretrainDataModule(torch.utils.data.Dataset):
    def __init__(self, pretrained_cfg: PretrainConfig, is_train):
        super(CriticPretrainDataModule, self).__init__()
        self.pretrained_cfg = pretrained_cfg


        self.root_dir = self.pretrained_cfg.pretrained_data_dir
        self.is_train = is_train

        # self.images = {}
        # self.images, self.images_len = self.set_images()
        # print()

        # if self.pretrained_cfg.agent.critic_nn.use_target_map:
        #     self.target_gt = []

        if self.pretrained_cfg.agent.critic_nn.use_occ:
            self.occ_2d = []

        if self.pretrained_cfg.agent.critic_nn.use_psd:
            self.psd_2d = []

        self.task_index_list = []
        self.create_gt_data()

    def __len__(self):
        return len(self.occ_2d)


    def __getitem__(self, index):
        data = {}

        if self.pretrained_cfg.agent.critic_nn.use_occ:
            occ_2d = torchvision.transforms.ToTensor()(self.process_occ_2d(index))
            occ_2d = occ_2d.long()
            data['occ_2d'] = occ_2d


        # if self.pretrained_cfg.agent.critic_nn.use_near_field_occ:
        #     occ_2d_near = torchvision.transforms.ToTensor()(self.process_occ_2d_near_field(index))
        #     occ_2d_near = occ_2d_near.long()
        #     ego_image_near_field = 1 - (torch.tensor(get_ego_image_utils(vehicle_cfg=self.pretrained_cfg.agent.vehicle,
        #                                                                  bev_image_size=self.pretrained_cfg.agent.bev.bev_image_size_near,
        #                                                                  bev_resolution=self.pretrained_cfg.agent.bev.bev_resolution_near)[..., 0]).unsqueeze(0) / 255.0)
        #     occ_2d_near_with_ego = occ_2d_near
        #     occ_2d_near_with_ego[ego_image_near_field != 0] = 0
        #     occ_2d_near_with_ego = occ_2d_near_with_ego.long()
        #     data["occ_2d_near"] = occ_2d_near_with_ego

        if self.pretrained_cfg.agent.critic_nn.use_psd:
            psd_2d = self.process_psd_2d(index)
            if psd_2d:
                psd_2d = torchvision.transforms.ToTensor()(psd_2d)

            # psd_2d = psd_2d.long()
            data['psd_2d'] = psd_2d

            if self.pretrained_cfg.param.pretrain_use_target:
                target_gt = self.mask_random_heatmap(psd_2d)
                data['target_gt'] = target_gt



        return data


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


    def process_occ_2d(self, index):
        # TODO: 有些mode是1，有些是L,注意统一
        return self.load_pil_image(self.occ_2d[index], mode='1')

    # def process_occ_2d_near_field(self, index):
    #     return self.load_pil_image(self.occ_2d_near_field[index], mode='1')

    def process_psd_2d(self, index):
        if self.psd_2d[index] == b'':
            return None
        return self.load_pil_image(self.psd_2d[index], mode='L')
        # return self.load_pil_image(self.psd_2d[index])

    def load_pil_image(self, image_path, mode='RGB'):
        # print(image_path)
        return Image.open(image_path).convert(mode)

    def get_all_tasks(self):
        all_tasks = []
        train_data_dir = os.path.join(self.root_dir, "train")
        val_data_dir = os.path.join(self.root_dir, "val")
        data_dir = train_data_dir if self.is_train == 1 else val_data_dir
        for scene_item in os.listdir(data_dir):
            scene_path = os.path.join(data_dir, scene_item)
            all_tasks.append(scene_path)
        return all_tasks

    def create_gt_data(self):
        all_tasks = self.get_all_tasks()

        for task_index, task_path in tqdm.tqdm(enumerate(all_tasks)):  # task iteration

            files = os.listdir(os.path.join(task_path, "occ"))
            files.sort()
            for file in files:
                self.task_index_list.append(task_index)
                if self.pretrained_cfg.agent.critic_nn.use_occ:
                    self.occ_2d.append(os.path.join(task_path, "occ", file))
                    # self.occ_2d_near_field.append(os.path.join(task_path, "occ_near", file))
                if self.pretrained_cfg.agent.critic_nn.use_psd:
                    self.psd_2d.append(os.path.join(task_path, "psd", file))

                # if self.pretrained_cfg.agent.critic_nn.use_target_map:
                #     self.target_gt.append(os.path.join(task_path, "target", file))


        self.format_transform()

    def format_transform(self):
        self.task_index_list = np.array(self.task_index_list).astype(np.uint16)
        if self.pretrained_cfg.agent.critic_nn.use_occ:
            self.occ_2d = np.array(self.occ_2d).astype(np.string_)
            # self.occ_2d_near_field = np.array(self.occ_2d_near_field).astype(np.string_)
        if self.pretrained_cfg.agent.critic_nn.use_psd:
            self.psd_2d = np.array(self.psd_2d).astype(np.string_)
        # if self.pretrained_cfg.agent.critic_nn.use_target_map:
        #     self.target_gt = np.array(self.target_gt).astype(np.string_)
