"""Encode one segmented map using the preprocessing used in the benchmark."""

import argparse
import pickle
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .densityinfo import DensityInfo
    from .model import SCUNet
else:
    from densityinfo import DensityInfo
    from model import SCUNet


ROOT = Path(__file__).resolve().parents[2]


def load_model(checkpoint=None, device="auto", threads=None):
    """Load a trusted Discovery checkpoint once for repeated map inference."""
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu.")
    if threads is None:
        threads = 1 if device.type == "cuda" else 8
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)

    # Match the float32 replay on both hosts. CPU and GPU reductions can differ.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = SCUNet(
        in_nc=1,
        config=[2] * 9,
        dim=64,
        drop_path_rate=0.3,
        input_resolution=48,
        head_dim=16,
        window_size=3,
    )
    path = checkpoint or ROOT / "ckpt" / "DensityTower.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"], strict=True)
    return model.float().to(device).eval()


def conv_ConstantPad3d(data_map, min_value):
    """Center the map in a cube whose side is the next multiple of 48."""
    side = ((max(data_map.shape) + 47) // 48) * 48
    padding = []
    for dim in reversed(data_map.shape):
        gap = side - dim
        padding.extend((gap // 2, gap - gap // 2))
    return nn.ConstantPad3d(tuple(padding), min_value)(data_map)


def preprocess_map(emdb_file_name):
    """Resample the complete input region at 1 Å before normalization."""
    path = Path(emdb_file_name)
    if not path.is_file():
        raise FileNotFoundError(path)
    info = DensityInfo(mrc_path=str(path))
    info.scale(apix=1.0)
    density = info.get_density()
    if density.ndim != 3 or density.numel() < 2 or not torch.isfinite(density).all():
        raise ValueError(f"Expected a finite 3D density map with at least two voxels: {path}")

    # The benchmark maps are already segmented. A second crop changes these
    # statistics and can also change the padded side length.
    std = density.std()
    if std != 0:
        density = (density - density.mean()) / std
    padded = conv_ConstantPad3d(density, density.min())
    return padded[None, None]


@torch.no_grad()
def inference(model, emdb_file_name, device=None):
    """Return the 128 float32 components used by the DateDB search."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()
    with torch.autocast(device_type=device.type, enabled=False):
        data = preprocess_map(emdb_file_name).to(device)
        embedding = model(data).reshape(128).cpu()
    if not torch.isfinite(embedding).all():
        raise ValueError(f"Non-finite density embedding for {emdb_file_name}")
    return list(embedding.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_data_dir", type=Path)
    parser.add_argument("input_data_name", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--threads", type=int, help="CPU threads (CPU 8, GPU 1)")
    parser.add_argument("--checkpoint", type=Path, help="Path to DensityTower.pth")
    parser.add_argument("--output", type=Path, help="Output embedding pickle")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    model = load_model(args.checkpoint, args.device, args.threads)
    embedding = inference(model, args.input_data_dir / args.input_data_name)
    stem = args.input_data_name.name.split(".")[0]
    output = args.output or ROOT / "results" / f"{stem}_densityembedding.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        pickle.dump([embedding], stream)


if __name__ == "__main__":
    main()
