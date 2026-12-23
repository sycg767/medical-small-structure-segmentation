"""B-portion portable inference. Imports exactly one network on demand."""
import hashlib
import importlib
import json
import os
from pathlib import Path

from shared.paths import ROOT, weight_path
from shared.dataset import sha256

MODEL_IDS = ("unet", "unetplusplus", "nnunet", "segformer_b2")
TASK_IDS = ("chase_db1", "duke_dme", "ultrasound", "octa500_3m_faz")

HANDOFF = Path(os.environ.get("MEDSEG_B_HANDOFF", ROOT / "data" / "B-handoff")).resolve()
ASSETS = HANDOFF / "b_models"


def _path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_model(*, model_id, task_id, device, checkpoint_path=None, config_path=None):
    """Load one selected model. Explicit relative paths use the repository root."""
    if model_id not in MODEL_IDS or task_id not in TASK_IDS:
        raise ValueError(f"Unknown B model or task: {model_id}/{task_id}")
    name = f"{model_id}_{task_id}"
    config = _path(config_path or f"configs/{name}.json")
    cfg = json.loads(config.read_bytes())
    expected_exp, digest = VERSIONS[name]
    if (cfg["model_id"], cfg["task_id"], str(cfg["spec_version"]),
        cfg.get("experiment_id", expected_exp)) != (model_id, task_id, "1.3", expected_exp):
        raise ValueError(f"Model/task/experiment mismatch: {config}")
    # The storage path can be changed without silently changing an inference parameter.
    settings = {k: v for k, v in cfg.items() if k not in ("checkpoint_path", "experiment_id")}
    raw = json.dumps(settings, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Different inference settings for {expected_exp}: {config}")
    if checkpoint_path is not None:
        path = _path(checkpoint_path)
    elif os.getenv("MEDSEG_B_HANDOFF") and not os.getenv("MEDSEG_CHECKPOINT_ROOT"):
        path = HANDOFF / cfg["checkpoint_path"]
    else:
        path = weight_path(cfg["checkpoint_path"])
        if not path.is_file() and not os.getenv("MEDSEG_CHECKPOINT_ROOT"):
            path = HANDOFF / cfg["checkpoint_path"]
    if sha256(path) != cfg["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch for {expected_exp}: {path}")

    import torch
    from .tiling import resolve_device, TiledPredictor
    requested = resolve_device(device)
    backend = importlib.import_module(f".{model_id}", __package__)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if model_id == "nnunet":
        return backend.build_predictor(cfg, state, requested)
    net = backend.build(cfg)
    net.load_state_dict(state, strict=True)
    return TiledPredictor(net.to(requested).eval(), requested, cfg)


# SHA-256 over the selected settings, independent of the local folder name.
VERSIONS = {
    "nnunet_chase_db1": [
        "B-EXP-015",
        "b49974f4a1b3e13128b9b815138fd8c956f0270671c881c704c0a69ae34f1f79"
    ],
    "nnunet_duke_dme": [
        "B-EXP-016",
        "47a07d87e121229a8b4c1ffe75f293e162a02e1bdd23ecb6c81161ddce2788b4"
    ],
    "nnunet_octa500_3m_faz": [
        "B-EXP-050",
        "7b99477c160dcf2cfda2cadd6bcee1c0d4ee79db43d50ec61eb3a8ac3d84c7fb"
    ],
    "nnunet_ultrasound": [
        "B-EXP-017",
        "10d8cc88438521c41360775e3ebd98617094c249ab402f15fb594be136d8f115"
    ],
    "segformer_b2_chase_db1": [
        "B-EXP-041",
        "8c19a026b9c4c1f3ca4de4af0c63c94eb6432610ca0ff6c2a10a31be9e4f86d6"
    ],
    "segformer_b2_duke_dme": [
        "B-EXP-042",
        "b3df03c929cb59a597a0f4578e01a20adf810ec68346299b47b5b3546c621e7d"
    ],
    "segformer_b2_octa500_3m_faz": [
        "B-EXP-053",
        "8d721f0c0f9a4e01ab6012bd69ab1dc4431636d69c8d6fde029897927c52e93e"
    ],
    "segformer_b2_ultrasound": [
        "B-EXP-045",
        "896460f5fe2989fd6ff71d96679e7857e69674b4a5220d020a892c8db00699b4"
    ],
    "unet_chase_db1": [
        "B-EXP-001",
        "221d5b911a6ad7c6bc55e5f62889c0f38e13de27ff0dc2bd08c146b411dbee92"
    ],
    "unet_duke_dme": [
        "B-EXP-002",
        "d6de3a11cb857341676bf35e904cc25de8850b1ad9e052dcda6beb5352ec6e1c"
    ],
    "unet_octa500_3m_faz": [
        "B-EXP-048",
        "af691aa0ff56f55bc15158b17d7c8d9e94ca024d605c81c406ae1f56ad6f7064"
    ],
    "unet_ultrasound": [
        "B-EXP-003",
        "da350eaa531abecf22e4e6039b577e559a0ae87d642f6eb454f00f3f8ac114ab"
    ],
    "unetplusplus_chase_db1": [
        "B-EXP-019",
        "8215fd8134080aff7a5b2b89050a75528f59c71c1637ac5a9ceb76e8092956e5"
    ],
    "unetplusplus_duke_dme": [
        "B-EXP-020",
        "bfb41f818cfe03f5fa129e99419096041ac5294f48a28e9bad60e821f2dd4610"
    ],
    "unetplusplus_octa500_3m_faz": [
        "B-EXP-051",
        "2af31acc931132db5dc1372cbdc5696c94934cffc2ef92280c2c510c9ed4474d"
    ],
    "unetplusplus_ultrasound": [
        "B-EXP-032",
        "c9ed0739cf8721dd72f2b23de6180497e3cc8d2b726188505da9f58c690f3153"
    ]
}
