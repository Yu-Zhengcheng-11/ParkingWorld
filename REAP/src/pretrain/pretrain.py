import os.path

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary, TQDMProgressBar


from loguru import logger
import shutil
import sys
import random
import pytorch_lightning as pl


from torch.utils.data import DataLoader

import numpy as np
import torch


sys.path.append("..")


from src.pretrain.pretrain_actor import ActorPretrainStrategyModule, ActorPretrainDataModule
from src.pretrain.pretrain_critic import CriticPretrainStrategyModule, CriticPretrainDataModule

from src.config.configs import PretrainConfig, PretrainParameterConfig

class PretrainDataloaderModule(pl.LightningDataModule):
    def __init__(self, pretrained_cfg: PretrainConfig, data_class):
        super().__init__()
        self.pretrained_cfg = pretrained_cfg
        self.train_loader = None
        self.val_loader = None

        self.data_class = data_class

    def setup(self, stage: str):
        print("batch_size: ", self.pretrained_cfg.param.pretrained_batch_size, "num_workers: ", self.pretrained_cfg.param.pretrained_num_workers)

        self.train_loader = DataLoader(dataset=self.data_class(pretrained_cfg=self.pretrained_cfg, is_train=1),
                                       batch_size=self.pretrained_cfg.param.pretrained_batch_size,
                                       shuffle=True,
                                       num_workers=self.pretrained_cfg.param.pretrained_num_workers,
                                       pin_memory=True,
                                       worker_init_fn=self.seed_worker,
                                       drop_last=True)
        self.val_loader = DataLoader(dataset=self.data_class(pretrained_cfg=self.pretrained_cfg, is_train=0),
                                     batch_size=self.pretrained_cfg.param.pretrained_batch_size,
                                     shuffle=False,
                                     num_workers=self.pretrained_cfg.param.pretrained_num_workers,
                                     pin_memory=True,
                                     worker_init_fn=self.seed_worker,
                                     drop_last=True)


    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def seed_worker(self, worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)


def init_cuda(pretrained_cfg: PretrainConfig):
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

def init_log(pretrained_cfg: PretrainConfig):
    logger.remove()
    logger.add(pretrained_cfg.param.log_dir + '/training_log_{time}.log', enqueue=True, backtrace=True, diagnose=True)


def finish_log(pretrained_cfg: PretrainConfig):
    project_root_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    source_log_path = os.path.join(project_root_dir, "log", os.path.basename(pretrained_cfg.param.log_dir))
    target_dir_path = os.path.join(project_root_dir, os.path.join(pretrained_cfg.param.log_dir, "code"), "log")
    target_log_path = os.path.join(target_dir_path, os.path.basename(pretrained_cfg.param.log_dir))
    os.makedirs(target_dir_path, exist_ok=True)
    shutil.copytree(source_log_path, target_log_path)

def init(pretrained_cfg: PretrainConfig):
    init_cuda(pretrained_cfg)
    init_log(pretrained_cfg)

def finish(pretrained_cfg: PretrainConfig):
    finish_log(pretrained_cfg)


def setup_callbacks(pretrained_cfg: PretrainConfig):
    ckpt_callback = ModelCheckpoint(dirpath=pretrained_cfg.param.log_dir,
                                    monitor='val_loss',
                                    save_top_k=3,
                                    mode='min',
                                    filename='{epoch:02d}-{val_loss:.2f}',
                                    save_last=True)
    progress_bar = TQDMProgressBar()
    model_summary = ModelSummary(max_depth=2)
    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    return [ckpt_callback, progress_bar, model_summary, lr_monitor]


def decorator_function(train_function):
    def wrapper_function(*args, **kwargs):
        init(*args, **kwargs)
        train_function(*args, **kwargs)
        finish(*args, **kwargs)
    return wrapper_function


@decorator_function
def train(config_obj: PretrainConfig):
    parking_trainer = Trainer(callbacks=setup_callbacks(config_obj),
                              logger=TensorBoardLogger(save_dir=config_obj.param.log_dir, default_hp_metric=False),
                              accelerator='gpu',
                              strategy=None,
                              devices=1,
                              max_epochs=config_obj.param.pretrained_epoch,
                              log_every_n_steps=2,
                              check_val_every_n_epoch=1,
                              profiler='simple')


    if config_obj.param.pretrained_mode == "critic":
        model = CriticPretrainStrategyModule(config_obj)
        data_class = CriticPretrainDataModule
    elif config_obj.param.pretrained_mode == "actor":
        model = ActorPretrainStrategyModule(config_obj)
        data_class = ActorPretrainDataModule
    else:
        raise ValueError(f"Unknown pretrain mode {config_obj.param.pretrained_mode}")

    model.load_pretrained_model(config_obj.param.pretrained_path)

    data = PretrainDataloaderModule(config_obj, data_class)
    parking_trainer.fit(model=model, datamodule=data)





def main():
    seed_everything(16)

    pretrained_cfg = PretrainConfig()

    pretrained_cfg.param.pretrained_num_workers = 32
    pretrained_cfg.param.pretrained_batch_size = 32

    train(pretrained_cfg)


import cv2
def save_tensor_as_image(tensor, filename):
    # 确保 tensor 在 CPU 上，并将其转换为 NumPy 数组
    tensor = tensor.cpu().detach()

    # 如果是 RGB 图像 (C, H, W)，需要转换成 [H, W, C] 形状
    tensor = tensor.permute(1, 2, 0)

    # 将张量的值从 [0, 1] 转换到 [0, 255] 并转换为 uint8
    img_array = tensor.numpy() * 255.0
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)

    # 转换为 PIL 图像并保存
    # img = Image.fromarray(img_array)
    # img.save(filename)
    cv2.imwrite(filename, img_array.squeeze())

if __name__ == '__main__':
    main()