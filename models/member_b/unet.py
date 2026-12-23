import torch
from .local.unet_backbone import UNet

class UNetLogits(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, inputs):
        return self.network(inputs)["out"]


def build(cfg):
    return UNetLogits(UNet(in_channels=3, num_classes=1, base_c=cfg['base_channels']))
