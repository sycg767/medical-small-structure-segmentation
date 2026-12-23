from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation
from . import ASSETS as BASE, sha256

def read(path):
    return json.loads(path.read_bytes())

REPO = 'nvidia/mit-b2'
REV = '3bb39e8739149c3777d0325349b2a6c32c6413db'
WEIGHTS = BASE / 'mit-b2'
HASHES = {
    'pytorch_model.bin': '4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f',
    'config.json': 'd9a879499e7d73e2b33af0638cee320b1070c8f0dadb620eac8907df3d18caa9',
    'preprocessor_config.json': 'd96ab2cb112985c19d5ea32f1d1f2369104fc78b1379f5ce26e33ca8646202a7'
}

class BinarySegFormer(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        for file, digest in HASHES.items():
            if (pretrained or file.endswith('.json')) and sha256(WEIGHTS / file) != digest:
                raise ValueError(f'Unexpected MiT-B2 artifact: {file}')
        processor = read(WEIGHTS / 'preprocessor_config.json')
        for name in ('mean', 'std'):
            self.register_buffer(name, torch.tensor(processor['image_' + name]).view(1,3,1,1))
        config = SegformerConfig.from_json_file(str(WEIGHTS / 'config.json'))
        config.num_labels = 1
        config.architectures = ['SegformerForSemanticSegmentation']
        self.net = SegformerForSemanticSegmentation(config)
        if pretrained:
            weights = torch.load(WEIGHTS / 'pytorch_model.bin', map_location='cpu', weights_only=True)
            enc = {k.removeprefix('segformer.'): v for k,v in weights.items() if k.startswith('segformer.')}
            if {k for k in weights if not k.startswith('segformer.')} != {'classifier.bias','classifier.weight'}:
                raise ValueError('Unexpected classification head')
            self.net.segformer.load_state_dict(enc, strict=True)
            print('PRETRAIN_PASS', REPO, REV, 'encoder_tensors', len(enc), flush=True)

    def forward(self, x):
        logits = self.net(pixel_values=(x - self.mean) / self.std).logits
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)


class JointNet(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.segmenter = BinarySegFormer(pretrained=pretrained)
        channels = self.segmenter.net.config.hidden_sizes[-1]
        self.projection = nn.Sequential(nn.Conv2d(channels,128,1), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(256,1))

    def forward(self, patches):
        return self.segmenter(patches)

    def classify(self, frames):
        net = self.segmenter
        features = net.net.segformer(pixel_values=(frames - net.mean) / net.std).last_hidden_state
        x = self.projection(features).flatten(2)
        pooled = torch.cat((x.mean(2), x.max(2).values), dim=1)
        return self.classifier(pooled).flatten()


def build(cfg):
    if cfg["pretrained_files"] != HASHES:
        raise ValueError("Unexpected MiT-B2 configuration")
    cls = JointNet if cfg["task_id"] == "ultrasound" else BinarySegFormer
    return cls(pretrained=False)
