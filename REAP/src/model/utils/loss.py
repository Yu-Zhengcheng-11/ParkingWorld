import torch

import torch.nn as nn



from src.reap_utils.freespace_utils import FreeSpaceBase

# class OCCLoss(nn.Module):
#     # 分类方案
#     def __init__(self, alpha=5.0, gamma=2.0):
#         super(OCCLoss, self).__init__()
#
#         self.alpha = alpha
#         self.gamma = gamma
#
#     def forward(self, pred, target):
#         b, c, h, w = pred.shape
#         pred_seg = pred.view(b, c, h, w)
#         gt_seg = target.view(b, h, w)
#
#         seg_loss = F.cross_entropy(pred_seg, gt_seg)
#
#         # # target_prob表示目标类别的预测概率， focal_factor是权重，目标类别的预测概率越小，权重应该越大
#         # pred_prob = F.softmax(pred, dim=1)  # 形状 [b, c, h, w]
#         # target_prob = pred_prob.gather(1, target)  # 形状 [b, 1, h, w]
#         # target_prob = target_prob.squeeze(1)  # 形状 [b, h, w]
#         # focal_factor = (1 - target_prob).pow(self.gamma)
#
#         # # 计算权重（背景权重 1，占据区域权重 alpha）
#         # weight = (1 - target) * self.alpha + target
#         # # seg_loss = seg_loss * focal_factor * weight
#         # seg_loss = seg_loss * weight
#         # return torch.mean(seg_loss)
#
#         return seg_loss



# class OCCLoss(nn.Module):
#     def __init__(self, alpha=3.0):
#         super(OCCLoss, self).__init__()
#         self.alpha = alpha
#
#     def forward(self, pred, target):
#         """
#         :param pred: 预测热图, 形状 [batch_size, channel, height, width]
#         :param target: 目标热图, 形状 [batch_size, channel, height, width]
#         :return: 计算后的损失
#         """
#         # 计算普通 MSE Loss
#         mse_loss = (pred - target) ** 2
#
#         # 计算权重（车位区域权重大，背景区域权重小）
#         weight = (1 - target) * self.alpha + target  # 车位区域 (target≈0) 的权重是 alpha，背景区域 (target≈1) 的权重是 1
#
#         # 计算加权 MSE Loss
#         weighted_loss = weight * mse_loss
#
#         return weighted_loss.mean()  # 取均值得到最终损失

# import kornia
import torch.nn.functional as F

class OCCLoss(nn.Module):
    def __init__(self, alpha=3.0, lambda_dice=1.0, lambda_edge=1.0):
        """
        :param alpha: 加权MSE中前景的权重
        :param lambda_dice: Dice Loss 的系数
        :param lambda_edge: Edge Loss 的系数
        :param use_sigmoid: 是否对pred使用 sigmoid 激活
        """
        super(OCCLoss, self).__init__()
        self.alpha = alpha
        # self.lambda_dice = lambda_dice
        # self.lambda_edge = lambda_edge
        # self.edge_detector = kornia.filters.Laplacian(1)

    def weighted_mse(self, pred, target):
        """
        加权MSE：前景（target ≈ 0）权重大，背景（target ≈ 1）权重小
        """
        weight = (1 - target) * self.alpha + target
        mse = (pred - target) ** 2
        return (weight * mse).mean()

    # def dice_loss(self, pred, target, eps=1e-6):
    #     """
    #     Soft Dice Loss，用于处理类别不平衡
    #     """
    #     intersection = (pred * target).sum(dim=(1, 2, 3))
    #     union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    #     dice = (2 * intersection + eps) / (union + eps)
    #     return 1 - dice.mean()

    # def edge_loss(self, pred, target):
    #     """
    #     基于Laplacian边缘的L1 loss
    #     """
    #     pred = pred.float()
    #     target = target.float()
    #     pred_edge = self.edge_detector(pred)
    #     target_edge = self.edge_detector(target)
    #     return F.l1_loss(pred_edge, target_edge)

    def forward(self, pred, target):
        """
        :param pred: 预测热图 [B, 1, H, W]
        :param target: GT 热图 [B, 1, H, W]
        """

        loss_mse = self.weighted_mse(pred, target)
        # loss_dice = self.dice_loss(pred, target)
        # loss_edge = self.edge_loss(pred, target)

        # total_loss = loss_mse + self.lambda_dice * loss_dice

        return loss_mse


class PSDLoss(nn.Module):
    def __init__(self, alpha=3.0):
        super(PSDLoss, self).__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        """
        :param pred: 预测热图, 形状 [batch_size, channel, height, width]
        :param target: 目标热图, 形状 [batch_size, channel, height, width]
        :return: 计算后的损失
        """
        # 计算普通 MSE Loss
        mse_loss = (pred - target) ** 2

        # 计算权重（车位区域权重大，背景区域权重小）
        weight = (1 - target) * self.alpha + target  # 车位区域 (target≈0) 的权重是 alpha，背景区域 (target≈1) 的权重是 1

        # 计算加权 MSE Loss
        weighted_loss = weight * mse_loss

        return weighted_loss.mean()  # 取均值得到最终损失


class PSDSelectLoss(nn.Module):
    def __init__(self, alpha_1=3.0):
        super(PSDSelectLoss, self).__init__()
        self.alpha_1 = alpha_1

    def forward(self, pred, target):
        mse_loss = (pred - target) ** 2

        # weight = 1
        weight = (1 - target) * self.alpha_1 + target  # 车位区域 (target≈0) 的权重是 alpha，背景区域 (target≈1) 的权重是 1


        # 计算加权 MSE Loss
        weighted_loss = weight * mse_loss

        return weighted_loss.mean()  # 取均值得到最终损失


class AutoEncoderLoss(nn.Module):
    def __init__(self, alpha_1=3.0):
        super(AutoEncoderLoss, self).__init__()
        self.alpha_1 = alpha_1

    def forward(self, pred, target):
        mse_loss = (pred - target) ** 2

        # weight = 1
        weight = (1 - target) * self.alpha_1 + target  # 车位区域 (target≈0) 的权重是 alpha，背景区域 (target≈1) 的权重是 1


        # 计算加权 MSE Loss
        weighted_loss = weight * mse_loss

        return weighted_loss.mean()  # 取均值得到最终损失

class ActionLoss(nn.Module):
    def __init__(self):
        super(ActionLoss, self).__init__()

    def forward(self, pred, target):
        mse_loss = (pred - target) ** 2

        return mse_loss.mean()  # 取均值得到最终损失

class GaussianNLLLoss(nn.Module):
    def __init__(self):
        super(GaussianNLLLoss, self).__init__()

    def forward(self, pred, target):
        mean = pred[..., :2]
        log_std = pred[..., 2:]
        std = torch.exp(log_std)
        var = std ** 2
        log_prob = -0.5 * ((target - mean) ** 2 / var + 2 * log_std + torch.log(torch.tensor(2 * torch.pi)))
        return -log_prob.mean()  # 最大化 log-prob == 最小化 NLL

class FreeSpaceBoxLoss(FreeSpaceBase):
    def __init__(self, lidar_range):
        super(FreeSpaceBoxLoss, self).__init__(lidar_range)
        self.lidar_range = lidar_range

    def forward(self, pred, target):
        mse_loss = (pred - target) ** 2

        return mse_loss.mean()  # 取均值得到最终损失

    def free_space_norm(self, input):
        return input / self.lidar_range

    def free_space_de_norm(self, input):
        return input * self.lidar_range



class TrajPointLoss(nn.Module):
    def __init__(self):
        super(TrajPointLoss, self).__init__()
        self.mse_loss = nn.MSELoss()

    def forward(self, pred, target):
        traj_point_loss = self.mse_loss(pred, target)
        return traj_point_loss