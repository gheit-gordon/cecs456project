"""Evaluate the saved CIFAKE baseline on clean, JPEG, and blurred test images."""

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


JPEG_QUALITY = 50
BLUR_RADIUS = 1.0
CONDITIONS = ("clean", "jpeg", "blur")
PROJECT_DIR = Path(__file__).resolve().parent


def jpeg_compress(image):
    with io.BytesIO() as stream:
        image.save(stream, format="JPEG", quality=JPEG_QUALITY)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def collate_images(batch):
    inputs = {condition: [] for condition in CONDITIONS}
    labels = []
    for image, label in batch:
        inputs["clean"].append(np.asarray(image))
        inputs["jpeg"].append(np.asarray(jpeg_compress(image)))
        inputs["blur"].append(np.asarray(image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))))
        labels.append(label)
    tensors = {
        condition: torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        for condition, images in inputs.items()
    }
    return tensors, torch.tensor(labels)


def load_baseline(device):
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 4 * 4, 1),
    ).to(device)
    checkpoint = torch.load(PROJECT_DIR / "cifake_baseline_cnn.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_baseline(device)
    dataset = ImageFolder(PROJECT_DIR / "archive" / "test")
    fake_index = dataset.class_to_idx["FAKE"]
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_images)
    threshold = checkpoint["fake_threshold"]
    scores = {condition: [] for condition in CONDITIONS}
    targets = []
    print(f"Evaluating {len(dataset):,} test images on {device}.", flush=True)
    for batch_number, (inputs, labels) in enumerate(loader, start=1):
        targets.extend(labels.eq(fake_index).tolist())
        for condition, pixels in inputs.items():
            normalized = pixels.to(device, dtype=torch.float32).div_(255).sub_(0.5).div_(0.5)
            probabilities = model(normalized).squeeze(1).sigmoid()
            scores[condition].extend(probabilities.cpu().tolist())
        if batch_number % 25 == 0 or batch_number == len(loader):
            print(f"Batches {batch_number}/{len(loader)}", flush=True)

    truth = np.asarray(targets)
    clean_correct = (np.asarray(scores["clean"]) >= threshold) == truth
    result = {
        "test_images": len(dataset), "fake_images": int(truth.sum()),
        "checkpoint_epoch": checkpoint["epoch"], "threshold": threshold,
        "device": str(device), "torch_version": str(torch.__version__),
        "jpeg_quality": JPEG_QUALITY, "blur_radius_pixels": BLUR_RADIUS,
        "conditions": {},
    }
    for name, probabilities in scores.items():
        pred = np.asarray(probabilities) >= threshold
        changed = np.flatnonzero(clean_correct & (pred != truth))
        result["conditions"][name] = {
            "f1": f1_score(truth, pred), "roc_auc": roc_auc_score(truth, probabilities),
            "confusion_matrix": confusion_matrix(truth, pred, labels=[False, True]).tolist(),
            "clean_correct_now_wrong": len(changed),
            "examples": [
                {
                    "image": Path(dataset.samples[i][0]).relative_to(PROJECT_DIR).as_posix(),
                    "true_class": "FAKE" if truth[i] else "REAL",
                    "clean_fake_score": scores["clean"][i], "modified_fake_score": probabilities[i],
                }
                for i in changed[:3]
            ],
        }
    output = PROJECT_DIR / "baseline_test_results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
