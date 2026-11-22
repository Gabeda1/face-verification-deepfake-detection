"""Run from the project environment: python milestone_test.py"""
import csv
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import pipeline

DATASET = "TheKernel01/140k-Real-and-Fake-Faces"
MODEL = "dima806/deepfake_vs_real_image_detection"
ROOT = Path(__file__).resolve().parent
DEST = ROOT / "private" / "benchmark"


def benchmark_pair():
    params = urlencode(dict(dataset=DATASET, config="default", split="train", offset=0, length=12))
    with urlopen("https://datasets-server.huggingface.co/rows?" + params, timeout=60) as response:
        data = json.load(response)
    labels = next(f["type"]["names"] for f in data["features"] if f["name"] == "label")
    samples = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for entry in data["rows"]:
        row = entry["row"]
        label = labels[row["label"]].lower()
        if label in samples or label not in {"real", "fake"}:
            continue
        sample_id = f"train-{entry['row_idx']}-{label}"
        with urlopen(row["image"]["src"], timeout=60) as response:
            with Image.open(response) as raw:
                image = raw.convert("RGB")
        image.save(DEST / f"{sample_id}.png")
        samples[label] = (sample_id, image)
        if len(samples) == 2:
            return samples
    raise ValueError("Could not locate both expected labels in the first 12 rows.")


def main():
    samples = benchmark_pair()
    classifier = pipeline("image-classification", model=MODEL, device=-1)
    rows = []
    for expected, (sample_id, image) in samples.items():
        scores = classifier(image, top_k=2)
        best = max(scores, key=lambda item: item["score"])
        rows.append(["deepfake", sample_id, expected, best["label"], best["score"], json.dumps(scores)])
    detector = MTCNN(keep_all=True, device="cpu")
    encoder = InceptionResnetV1(pretrained="vggface2").eval()
    sample_id, image = samples["real"]
    faces = detector(image)
    if faces is None or len(faces) != 1:
        raise ValueError("Expected one detectable face in the benchmark real image.")
    with torch.inference_mode():
        vectors = encoder(torch.cat([faces, faces], dim=0))
        similarity = torch.nn.functional.cosine_similarity(vectors[:1], vectors[1:]).item()
    rows.append(["verification self-comparison", sample_id, "near 1", "", similarity,
                 "Same crop twice. Verifies inference only. Collect distinct consented photos for enrollment testing."])
    output = ROOT / "benchmark_results.csv"
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "sample_id", "expected", "predicted_label", "score", "details"])
        writer.writerows(rows)
    os.replace(temp, output)
    print(f"Saved {output}")
    for row in rows:
        print(*row[:5], sep=" | ")


if __name__ == "__main__":
    main()
