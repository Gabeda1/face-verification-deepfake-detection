"""Part 1 combined classifier, run on the same login capture as FaceNet."""
import os
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from torchvision import transforms
from transformers import pipeline

class PortraitDetector:
    def __init__(self):
        weights = os.environ.get("PORTRAIT_ONNX") or hf_hub_download("ChrisBeischl/LoRA-deepfake-detection", "model_quint8.onnx")
        self.session = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        self.prepare = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406], [.229,.224,.225]),
        ])
        self.general = pipeline("image-classification", model=os.environ.get("SIGLIP_DIR", "Ateeqq/ai-vs-human-image-detector"), device=-1)

    def predict(self, image):
        tensor = self.prepare(image).unsqueeze(0).numpy()
        name = self.session.get_inputs()[0].name
        logit = self.session.run(None, {name: tensor})[0].item()
        portrait = torch.sigmoid(torch.tensor(-logit)).item()
        scores = self.general(image, top_k=None)
        general = next(item["score"] for item in scores if item["label"].lower() == "ai")
        return portrait, general

