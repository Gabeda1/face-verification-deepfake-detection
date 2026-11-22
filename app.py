import streamlit as st
import torch
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import pipeline

@st.cache_resource
def verification_models():
    return MTCNN(keep_all=True, device="cpu"), InceptionResnetV1(pretrained="vggface2").eval()

@st.cache_resource
def deepfake_detector():
    return pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection", device=-1)

def read_photo(upload):
    with Image.open(upload) as source:
        return ImageOps.exif_transpose(source).convert("RGB")

def embedding(image, detector, encoder):
    faces = detector(image)
    if faces is None or len(faces) != 1:
        raise ValueError("Choose a photo with exactly one clearly visible face.")
    with torch.inference_mode():
        return encoder(faces)

st.title("Face verification and deepfake detection")
st.caption("Local class demo. Enrollment lasts for this browser session.")
reference = st.file_uploader("Enrollment photo", type=["jpg", "jpeg", "png"])
consent = st.checkbox("I have permission to use this photo for enrollment.")
if st.button("Enroll", disabled=reference is None or not consent):
    try:
        detector, encoder = verification_models()
        st.session_state["reference"] = embedding(read_photo(reference), detector, encoder)
        st.success("Face enrolled.")
    except (ValueError, OSError) as error:
        st.error(str(error))
if st.button("Clear enrollment"):
    st.session_state.pop("reference", None)
probe = st.file_uploader("Test photo (consented or approved benchmark)", type=["jpg", "jpeg", "png"])
if st.button("Verify face", disabled=probe is None or "reference" not in st.session_state):
    try:
        detector, encoder = verification_models()
        vector = embedding(read_photo(probe), detector, encoder)
        score = torch.nn.functional.cosine_similarity(st.session_state["reference"], vector)
        st.metric("Face cosine similarity", f"{score.item():.4f}")
    except (ValueError, OSError) as error:
        st.error(str(error))

if st.button("Analyze photo", disabled=probe is None):
    try:
        scores = deepfake_detector()(read_photo(probe), top_k=2)
        st.subheader("Deepfake detector output")
        st.json(scores)
    except (ValueError, OSError) as error:
        st.error(str(error))
