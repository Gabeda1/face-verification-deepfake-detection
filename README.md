# DSC 4354 · Face verification and deepfake detection

Team repository (from Part 2) https://github.com/Gabeda1/face-verification-deepfake-detection

## Run locally

Extract the whole ZIP. On the original Windows demo machine double-click Start.cmd. It checks for the earlier classroom environment and weights under Documents/Codex/2026-11-21/new-chat. Otherwise it uses the Windows Python launcher and a local virtual environment. Keep the window open. If Streamlit asks for an optional email, press Enter to skip it. Use the exact local URL it prints, allow camera access and click Load models before demo. Stop with Ctrl+C.

For a clean installation use 64-bit Python 3.11, internet access and a webcam. Run these commands in the extracted folder.

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1

On macOS or Linux use python3.11 to create the environment and .venv/bin/python for the last two commands. The first load downloads large model weights. If the Windows launcher cannot find Python, use the manual commands with your installed interpreter. If a camera is busy, close other video apps and allow access in the browser. Keep the same tab through all trials. Refreshing can reset enrollment.

## Rehearsal and live demonstration

Prepare a consenting volunteer and two private still images of that volunteer, a genuine frontal photo and a synthetic version. Keep both off GitHub. Choose someone who has no profile in this session. A second phone can display the real photo. A JPG or PNG on the laptop works for testing the fake.

1. Clear participant and trial history. Enroll using Camera, consent and a fresh front view. Take a separate front capture using Webcam, press Evaluate and turn to either side. Then follow both prompts in order. The app randomly asks you to face forward either before or after the opposite turn. Forward requires an absolute shift below 0.12. Keep both eyes visible. Wait for the final live login message.
2. Keep the same reference. Select Saved image. Evaluate the fake. Either portrait >= 0.50 or saved-image AI >= 0.99 triggers the fake check. If presenting via webcam instead, keep the same image in view throughout. A wrong-person or movement rejection alone does not demonstrate deepfake detection.
3. Select Webcam. Present the real photo on a separate display for the front view and all three pose prompts. Keep the display stationary and the actual volunteer out of frame. Look for a passing identity and portrait result followed by missing opposite turns. A file upload cannot demonstrate this. A failure to locate a face is inconclusive.
4. Download scores only before clearing. Open Presentation.html in a browser, use F11 and arrow keys. On slide 8 load trials.json locally. The file stays in the browser and must be reselected after refresh. Scroll for additional trials. Keep scores private. Clear the app after use.
5. For each attempt report the input, expected outcome, observed reason and whether it matched. Record incomplete attempts separately. Repeat each condition if time allows and keep failures. A false accept is an unauthorized live login. A false reject is a legitimate participant denied login. Keep the thresholds fixed during evaluation.

## Speaking plan

One member explains enrollment and verification on slides 1–5. The other explains poses, the log and trained detectors on slides 6–9. Discuss the evidence, missed upload and limits on slides 10–13 together. Then switch to the app. One member operates the camera while the other explains the displayed scores. Enroll a new consenting volunteer on the spot and test both the synthetic and genuine pictures of that same volunteer. Keep a private record of trial numbers. Explain any misses. Slide 8 reads the local scores file.

## Implementation and limits

models.py locates one face using MTCNN, encodes it with InceptionResnetV1 trained on VGGFace2 and crops a 35% margin for classifiers. portrait_detector.py uses the ONNX portrait classifier and a general SigLIP model. decisions.py applies cosine >= 0.70, portrait fake < 0.50 and opposite signed turns of magnitude >= 0.12 relative to the initial nose offset. These provisional cutoffs have no population-level calibration. On webcam captures the AI score remains advisory. Saved images trigger rejection at SigLIP AI >= 0.99 or portrait >= 0.50. Genuine uploads may trigger false alarms. Trials are numbered automatically. Note which trial number corresponds to each test. Uploaded files cannot grant login. Enrollment assumes a trusted operator. Snapshot movement cannot establish continuous presence or rule out prerecorded motion. This is a classroom prototype.

## Reproduce checks

    python test_rules.py
    python replay_check.py path/to/authorized_frontal_photo.jpg
    python probe.py path/to/authorized_frontal_photo.jpg

The first uses synthetic scores. The second replaces camera widgets with repeated bytes and exercises real inference through Streamlit AppTest. The last scores the original and mirror. Use a real single-face test photo that passes the portrait gate. A different photo may yield different results. The bundled tests contain no images.

Observed in the existing Windows environment with the cached benchmark-real.jpg, identical frames gave cosine 1.0000, portrait 0.00000889, advisory 0.000138 and three zero shifts in the revised replay test. The app rejected for liveness. The mirror scored 0.9540 and 0.00007560 for identity and portrait. The earlier live login in Part 2 used two turns. Rehearse the new sequence before presentation.

## Repository handoff

Use a new branch of the team repository. Copy these extracted source files including .gitignore into its root. Review tracked files separately because ignore rules do not remove existing tracked images. Do not publish participant photos, face screenshots, videos, embeddings, trial logs, consent forms, weights or environment folders. Review the staged diff before the team publishes. Verify the repository link and test on the actual presentation laptop.

## Model references

- https://github.com/timesler/facenet-pytorch
- https://huggingface.co/ChrisBeischl/LoRA-deepfake-detection
- https://huggingface.co/Ateeqq/ai-vs-human-image-detector

## v2 failure analysis and retest

The reported fake produced match 0.703431, portrait 0.000073 and AI 0.999408. The original upload check missed it because the portrait classifier scored it low and AI was advisory. No login occurred. Replaying those scores in the new saved-image path triggered suspected synthetic image. This is a regression test using known scores, not independent evaluation. Model weights are unchanged.

Choose Photos to enroll the original, then Saved image to evaluate the fake. For a control, repeat with a separate genuine photo. Save both outcomes, including false positives. For the live demonstration use a consenting participant. The webcam uses a separate liveness challenge. The general AI detector cannot establish the specific manipulation technique.

## AI tool usage log

We used AI coding assistants (ChatGPT and Claude) while building this project. Where they helped:

- Drafting and refactoring the Streamlit app, the decision logic and the helper modules (app.py, decisions.py, models.py, portrait_detector.py).
- Debugging setup and model issues: the macOS certificate error on the FaceNet weight download, the ONNX and transformers wiring, and the deepfake detector's reversed labels (which we handle by flipping the ONNX output).
- Writing the unit tests (test_rules.py) and the replay and probe check scripts (replay_check.py, probe.py).
- Drafting and styling the slide deck (Presentation.html) and tightening wording in this README.

ChatGPT also reviewed the rubric, added random pose ordering and helped test the decision logic. Trial scores, screenshots and example images were supplied during troubleshooting. The code package excludes these private materials. Use only authorized samples.

## Model and data notes

The ChrisBeischl model adapts a ViT-B/16 using low-rank updates to attention layers. It was trained on 140K Real and Fake Faces, with Flickr photos and StyleGAN2 examples. The ONNX classifier consumes a normalized 224 by 224 crop after resizing. Attention combines patches to capture learned cues such as inconsistent texture. The app converts the real-class logit into a fake score using sigmoid of the negated logit. It cannot diagnose specific artifacts.

The Ateeqq SigLIP classifier processes the same face region with its own image processor. Its transformer combines patch features for two-class image classification. The model card reports 60,000 AI images and 60,000 human images. Texture and compression patterns can influence classification, and a high score is not proof of a face swap. The webcam false alarm is why this model gates uploads only.

Benchmark source https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces
See the three model links above. The earlier scores come from the team Part 2 report and the reported saved-image trial. This project uses Streamlit, PyTorch, torchvision, Pillow, Transformers, Hugging Face Hub and ONNX Runtime.
