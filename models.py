import io
import streamlit as st
import torch
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import pipeline

@st.cache_resource
def verification_models():
    return MTCNN(keep_all=True, thresholds=[0.6, 0.7, 0.95], device="cpu"), InceptionResnetV1(pretrained="vggface2").eval()

def read_photo(upload):
    with Image.open(upload) as source:
        return ImageOps.exif_transpose(source).convert("RGB")

def embedding(image, detector, encoder):
    faces = detector(image)
    if faces is None or len(faces) != 1:
        raise ValueError("Choose a photo with exactly one clearly visible face.")
    with torch.inference_mode():
        return encoder(faces)

def face_crop(image, detector, margin=0.35):
    """Crop to the single detected face (plus margin) so the deepfake detectors
    judge the face being authenticated, not the whole room. Full webcam frames
    made SigLIP false-fire as 'AI' on genuine users."""
    boxes, _ = detector.detect(image)
    if boxes is None or len(boxes) != 1:
        raise ValueError("Choose a photo with exactly one clearly visible face.")
    x1, y1, x2, y2 = boxes[0]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return image.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                       min(image.width, int(x2 + mx)), min(image.height, int(y2 + my))))

@st.cache_resource
def combined_detector():
    from portrait_detector import PortraitDetector
    return PortraitDetector()
