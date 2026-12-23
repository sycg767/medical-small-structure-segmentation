"""Drop-in entry point for shared.registry. Uses the B inference package."""
from models.member_b import load_model as _load

MODEL_ID = "segformer_b2"


def load_model(*, task_id, device, checkpoint_path=None, config_path=None):
    return _load(model_id=MODEL_ID, task_id=task_id, device=device,
                 checkpoint_path=checkpoint_path, config_path=config_path)
