import torch
from torch import nn
from .local.nested import generic_UNetPlusPlus as source

DIGEST = '8fe00a40337dbe25f5783ad6872a0e23306c137a32af7dd900ddf84c59df68a1'
BACKBONE = '666c1a70ec932708f36f535e25c8cbdedb5d148f0a51e8e2d82e05733fd1f20c'


def build_model(cfg):
    if cfg['archive_sha256'] != DIGEST or cfg['backbone_sha256'] != BACKBONE:
        raise ValueError('Unexpected source')
    return source.Generic_UNetPlusPlus(
        input_channels=3, base_num_features=cfg['base_channels'], num_classes=1,
        num_pool=5, norm_op=nn.InstanceNorm2d, norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op_kwargs={'p': 0, 'inplace': True}, convolutional_pooling=True,
        convolutional_upsampling=True, deep_supervision=False, final_nonlin=nn.Identity())


class JointNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.segmenter = build_model(cfg)
        self.segmenter._deep_supervision = True
        channels = self.segmenter.conv_blocks_context[-1][-1].output_channels
        self.projection = nn.Sequential(nn.Conv2d(channels,128,1), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(256,1))

    def forward(self, patches):
        return self.segmenter(patches)

    def classify(self, frames):
        features = frames
        for block in self.segmenter.conv_blocks_context:
            features = block(features)
        x = self.projection(features).flatten(2)
        pooled = torch.cat((x.mean(2), x.max(2).values), dim=1)
        return self.classifier(pooled).flatten()


def build(cfg):
    if cfg['task_id'] == 'ultrasound':
        net = JointNet(cfg)
        net.segmenter.do_ds = False
        return net
    return build_model(cfg)
