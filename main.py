"""Evaluate the saved DB-MambaDiff CNNs. Use --generate to also regenerate samples."""

import argparse
import csv
import hashlib
import json
import lzma
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULT = ROOT / "result"
DATASETS = {
    "houston": "houston_size301111_div1_ori.pth",
    "huzhou": "huzhou_size301111_div1_remove8_rmwater.pth",
    "indian": "indian_size301111_div5_ori.pth",
    "pavia": "pavia_size301111_div1_ori.pth",
    "salinas": "salinas_size301111_div1_ori.pth",
}


def restore_dataset(dataset, manifest):
    directory = DATA / "pre_process"
    path = directory / DATASETS[dataset]
    entry = manifest[path.name]
    digest = hashlib.sha256()
    if path.exists():
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Existing dataset failed SHA-256 verification: {path}")
        return path

    parts = directory / (path.name + ".parts")
    temporary = tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    try:
        with temporary as output:
            for index in range(1, entry["parts"] + 1):
                with lzma.open(parts / f"{index:04d}.xz", "rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
            if output.tell() != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Dataset failed verification: {path.name}")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    print(f“Restored {path.name}”)
    return path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--generate", action="store_true",
                       help="Also save newly synthesized samples and balanced sets in result/generated.")
    modes.add_argument("--restore-only", action="store_true",
                       help="Restore and verify the original .pth files, then exit.")
    return parser.parse_args()


def dataset_paths(selection):
    with (DATA / "pre_process" / "parts.json").open(encoding="utf-8") as stream:
        manifest = {entry["name"]: entry for entry in json.load(stream)}
    for dataset in (DATASETS if selection == "all" else [selection]):
        yield dataset, restore_dataset(dataset, manifest)


if __name__ == "__main__":
    args = parse_args()
    if args.restore_only:
        for dataset, path in dataset_paths(args.dataset):
            print(f"{dataset}: verified {path.name}")
        sys.exit(0)


import torch
from torch import nn
import causal_conv1d


class Basic2DCNN(nn.Module):
    """Architecture from evaluate_method/basiccnn/basiccnn.py used by the checkpoints."""

    def __init__(self, input_channels, num_classes, window_size=11):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * (window_size // 4) ** 2, 256),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.conv3(self.conv2(self.conv1(x)))
        return self.fc(features.flatten(1))


def generate(dataset, split, device):
    # The original generator imports its sibling vmamba_model by module name.
    sys.path.insert(0, str(ROOT / "main"))
    try:
        import diff_mam_super as generator
    finally:
        sys.path.pop(0)

    generator.set_seed(42)
    x_train = split["X_train"].float()
    y_train = split["y_train"].long()
    classes = int(y_train.max()) + 1
    denoiser, diffusion = generator.train_model(
        x_train, y_train, num_classes=classes, epochs=500, batch_size=32,
        lr=2e-4, T=150, device=device, loss_weights=(1.0, 0.7, 0.3, 0.05),
        early_stopping=True, patience=40, min_delta=1e-4,
    )
    x_bal, y_bal, x_gen, y_gen = generator.generate_balanced_dataset(
        denoiser, diffusion, x_train, y_train, num_classes=classes,
        target="max", eta=0.0, device=device,
    )
    output = RESULT / "generated"
    output.mkdir(exist_ok=True)
    for kind, x, y, seed in (
        ("balanced", x_bal, y_bal, 42), ("generated", x_gen, y_gen, 43),
    ):
        x, y = generator.shuffle_xy(x, y, seed=seed)
        path = output / f"{dataset}_DBVMambaDiff_{kind}.pth"
        torch.save({f"X_{kind}": x, f"y_{kind}": y}, path)


@torch.inference_mode()
def evaluate(dataset, split, device):
    balanced = torch.load(DATA / "balanced" / f"{dataset}_DBVMambaDiff_balanced.pth",
                          map_location="cpu", weights_only=False)
    checkpoint = torch.load(DATA / "cnn_params" / f"{dataset}_DBVMambaDiff_cnn.pth",
                            map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    x_train, y_train = balanced["X_balanced"], balanced["y_balanced"]
    x_test, y_test = split["X_test"], split["y_test"]
    shape = (config["input_channels"], config["window_size"], config["window_size"])
    for x, y in ((x_train, y_train), (x_test, y_test)):
        if x.shape[1:] != shape or y.shape != (len(x),) or len(x) == 0:
            raise ValueError(f"{dataset}: inconsistent patch or label dimensions")
    if not torch.equal(y_train.unique(sorted=True), torch.arange(config["num_classes"])):
        raise ValueError(f"{dataset}: training labels do not match CNN classes")

    model = Basic2DCNN(config["input_channels"], config["num_classes"], config["window_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    batch_size = int(checkpoint["train_config"]["batch_size"])
    correct = 0
    for start in range(0, len(y_test), batch_size):
        batch = x_test[start:start + batch_size].float().contiguous().to(device)
        predicted = model(batch).argmax(dim=1).cpu()
        correct += (predicted == y_test[start:start + batch_size]).sum().item()
    return correct, len(y_test)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.generate and device.type != "cuda":
        raise SystemExit("--generate requires CUDA for the Mamba selective scan")
    RESULT.mkdir(exist_ok=True)
    rows = []
    for dataset, path in dataset_paths(args.dataset):
        split = torch.load(path, map_location="cpu"， weights_only=False)
        if args.generate:
            generate(dataset, split, device)
        correct, total = evaluate(dataset, split, device)
        oa = 100 * correct / total
        print(f"{dataset}: OA = {oa:.4f}% ({correct}/{total})")
        rows.append((dataset, correct, total, f"{oa:.6f}"))
        del split

    filename = "oa.csv" if args.dataset == "all" else f"{args.dataset}_oa.csv"
    with (RESULT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "correct", "test_samples", "OA_percent"))
        writer.writerows(rows)


if __name__ == "__main__":
    main(args)
