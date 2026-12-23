"""Only import the verified U-Net and U-Net++ backbones from the offline package."""
from .. import ASSETS, sha256

EXPECTED = {
  "unet_backbone.py": "87d12cc593276c2fda54e9f5e6179fd3b6c0107116ee36951f4111ceed241e98",
  "nested/__init__.py": "2967ba80943e33cfd6041c165e4f0e98501711d98191960a249f4374499c7ec7",
  "nested/generic_UNetPlusPlus.py": "43e717a5daa14fdf29af63b15efbf250f65a205f3a5c604a75c382a2f3568927",
  "nested/initialization.py": "4c733228b661a1ddb0e7709fd933aadf4efee6227ca42c1024a968ad38bfd570",
  "nested/nd_softmax.py": "283acb2958e03aafe8419ce405b6f3e3ebfec3246a66258317dd586042f87b26",
  "nested/neural_network.py": "606c99cfc72a3540da1fdc97bf1ded508f41cb2e72e844957516e767a0db07b9",
  "nested/random_stuff.py": "0297f6723582b3336f9721537cf23ee83f39f4bdedda89046ca5da3e2279637e",
  "nested/to_torch.py": "c0b096c78da9465d081295b2f1f65177d3817584ee1bdc4303106f5fad4bdf5f"
}

for relative, expected in EXPECTED.items():
    source = ASSETS / relative
    if not source.is_file() or sha256(source) != expected:
        raise RuntimeError(f"Check MEDSEG_B_HANDOFF and the local backbone: {relative}")

__path__ = [str(ASSETS)]
