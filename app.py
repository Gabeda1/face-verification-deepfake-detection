import streamlit as st
import torch
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import pipeline

@st.cache_resource
def verification_models():
    return MTCNN(keep_all=True, thresholds=[0.6, 0.7, 0.95], device="cpu"), InceptionResnetV1(pretrained="vggface2").eval()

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
        st.session_state.pop("challenge", None)
        st.success("Face enrolled.")
    except (ValueError, OSError) as error:
        st.error(str(error))
if st.button("Clear enrollment"):
    st.session_state.pop("reference", None)
    st.session_state.pop("challenge", None)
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
from decisions import MATCH, verdict, turn_offset
import secrets

@st.cache_resource
def combined_detector():
    from portrait_detector import PortraitDetector
    return PortraitDetector()

def record_trial(stage, identity, portrait, ai, decision, movement=None):
    st.session_state.setdefault("trial_results", []).append({
        "stage": stage, "identity_similarity": identity,
        "portrait_fake": portrait, "siglip_ai": ai, "decision": decision,
        "directional_motion": movement,
    })

st.header("Prototype login")
st.caption("Use a webcam for live login. Upload mode evaluates saved samples. Identity threshold 0.70 is provisional.")
mode = st.radio("Login input", ["Webcam", "Saved sample"])
capture = st.camera_input("Capture a front-facing login photo") if mode == "Webcam" else probe
if st.button("Log in", disabled=capture is None or "reference" not in st.session_state):
    st.session_state.pop("challenge", None)
    try:
        capture.seek(0)
        photo = read_photo(capture)
        detector, encoder = verification_models()
        vector = embedding(photo, detector, encoder)
        similarity = torch.nn.functional.cosine_similarity(st.session_state["reference"], vector).item()
        portrait, ai = combined_detector().predict(photo)
        answer = verdict(similarity, portrait, ai)
        st.write("Evaluated capture", capture.name)
        st.metric("Identity cosine similarity", f"{similarity:.4f}")
        st.write(f"Portrait fake score {portrait:.6f} (cutoff 0.50) | SigLIP AI score {ai:.6f} (cutoff 0.99)")
        stage_result = "Challenge requested" if answer == "Accept" and mode == "Webcam" else answer
        record_trial(mode, similarity, portrait, ai, stage_result)
        if answer == "Accept" and mode == "Webcam":
            _, _, points = detector.detect(photo, landmarks=True)
            if points is None or len(points) != 1:
                raise ValueError("Could not locate one face for the challenge.")
            st.session_state.challenge = (secrets.choice([-1, 1]), turn_offset(points[0]), secrets.token_hex(8))
            st.info("Identity and detector checks passed. Complete the head turn.")
        elif answer == "Accept":
            st.success("Accept (saved-sample test only)")
        else:
            st.error(answer)
    except Exception as error:
        st.error(f"Login incomplete: {error}")

if "challenge" in st.session_state:
    direction, baseline, token = st.session_state.challenge
    side = "left" if direction < 0 else "right"
    st.write(f"Turn your head so your nose moves toward the {side} edge of the captured image.")
    response = st.camera_input("Capture your response", key=token)
    if st.button("Check response", disabled=response is None):
        st.session_state.pop("challenge")
        try:
            response.seek(0)
            photo = read_photo(response)
            detector, encoder = verification_models()
            vector = embedding(photo, detector, encoder)
            _, _, points = detector.detect(photo, landmarks=True)
            similarity = torch.nn.functional.cosine_similarity(st.session_state["reference"], vector).item()
            portrait, ai = combined_detector().predict(photo)
            answer = verdict(similarity, portrait, ai)
            offset = (turn_offset(points[0]) - baseline) * direction
            st.write(f"Identity {similarity:.4f} | Portrait fake {portrait:.6f} | SigLIP AI {ai:.6f} | Requested turn {offset:.3f} (minimum 0.12)")
            if answer == "Accept" and offset < 0.12:
                answer = "Reject (suspected fake or spoof)"
            record_trial("Webcam response", similarity, portrait, ai, answer, offset)
            if answer == "Accept" and offset >= 0.12:
                st.success("Accept")
            else:
                st.error(answer if answer != "Accept" else "Reject (suspected fake or spoof)")
        except Exception as error:
            st.error(f"Challenge incomplete: {error}")

if st.session_state.get("trial_results"):
    import json
    with st.expander("Trial results"):
        st.json(st.session_state.trial_results)
        st.download_button("Download scores", json.dumps(st.session_state.trial_results, indent=2),
                           file_name="part2-trials.json", mime="application/json")

