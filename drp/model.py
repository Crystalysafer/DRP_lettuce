"""The Swin-T cultivar and imaging-date model used in the lettuce study."""

import torch
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t


class Projector(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, 256, bias=False), nn.BatchNorm1d(256),
                                 nn.ReLU(inplace=True), nn.Linear(256, 256))

    def forward(self, features):
        return self.net(features)


class ClassificationHead(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.fc = nn.Linear(256, classes)

    def forward(self, features):
        return self.fc(features)


class LettuceMTL(nn.Module):
    def __init__(self, cultivars=220, dates=6, *, imagenet=False):
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if imagenet else None
        self.backbone = swin_t(weights=weights)
        width = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.g_c = Projector(width)
        self.g_t = Projector(width)
        self.head = ClassificationHead(cultivars)
        self.date_head = ClassificationHead(dates)

    def forward(self, images):
        features = self.backbone(images)
        cultivar = self.g_c(features)
        temporal = self.g_t(features)
        return cultivar, temporal, self.head(cultivar), self.date_head(temporal)


def cross_correlation_loss(cultivar, temporal):
    cultivar, temporal = cultivar.float(), temporal.float()
    z_c = (cultivar - cultivar.mean(dim=0)) / (cultivar.std(dim=0) + 1e-5)
    z_t = (temporal - temporal.mean(dim=0)) / (temporal.std(dim=0) + 1e-5)
    return ((z_c.T @ z_t) / cultivar.shape[0]).square().sum()
