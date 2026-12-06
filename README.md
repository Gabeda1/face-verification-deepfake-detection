# Face verification and deepfake detection
November 22 setup milestone. Local CPU prototype for two teammates.

## Run in VS Code on Windows
Use 64-bit Python 3.10. In PowerShell from this folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

The first model load needs internet access and downloads pretrained weights. Record your Python version and the output of pip freeze once a clean install succeeds.

## Milestone tests
1. Obtain signed consent before collecting any participant images. Keep forms, photos and saved embeddings outside Git. The checkbox records an acknowledgment only.
2. Enroll one clear photo. Analyze a different consented photo of the same participant, then one of a different consented participant. Record both cosine scores. Larger scores indicate more similar embeddings. No decision threshold has been calibrated.
3. Analyze one labeled real and one labeled fake benchmark image. Record the dataset, sample identifiers, expected labels and both output scores. The classifier receives the original image. MTCNN crops faces for the identity model.
4. Test a group photo or empty scene. Enrollment should ask for exactly one face.
5. Save deidentified results in results.csv. Record disagreements as observed. A successful inference means the model produced output.
6. Reproduce on the second teammate's machine.

## Suggested division
Gabe: face preprocessing, enrollment, same/different-person tests.
Partner: select licensed benchmark samples, run deepfake tests and record provenance.
Both: review results and verify setup from a fresh clone.

## Models
https://github.com/timesler/facenet-pytorch
https://huggingface.co/dima806/deepfake_vs_real_image_detection


## Enrollment and verification result
On Windows with Python 3.12.5, MTCNN detected one face in each of two distinct participant-provided photos. The car selfie served as the enrollment reference, and the indoor portrait served as the probe. Each crop was 160 by 160 pixels. FaceNet (InceptionResnetV1 with VGGFace2 weights) produced a cosine similarity of 0.8372 on CPU. This single same-person trial demonstrates inference. A decision threshold and accuracy estimate would require additional labeled comparisons.

In the app, select the enrollment photo, confirm permission, and click Enroll. Select the second image under Test photo and click Verify face. Analyze photo runs the separate deepfake classifier. Clear enrollment removes the session reference.

The Streamlit test supplied the two files in memory and exercised the actual enrollment, verification and clearing buttons. The app displayed 0.8372. The native file picker was not exercised.

## Part 2 functional prototype

Start the app using the Windows setup commands above (64-bit Python 3.10). Allow the first run to download the checkpoints. Enrollment requires one face. The reference lives in the current Streamlit session. The original Analyze photo button runs the Part 1 baseline. Use **Log in** for the integrated Part 2 decision.

In Webcam mode, take a front-facing photo. The app compares it with the reference using FaceNet and runs both detection checkpoints. If either fake score crosses its cutoff, it rejects the attempt. Otherwise it requires a cosine similarity of at least 0.70. A matching webcam attempt then receives a random left/right head-turn prompt. The second capture must also pass identity and detection. The app compares nose displacement relative to eye spacing between captures. It requires at least 0.12 in the requested direction. Each response consumes its challenge. This is an experimental two-frame check. Its thresholds and replay resistance still need evaluation. Saved sample mode reports model decisions on existing images and does not count as a live login.

### Model sources

- FaceNet InceptionResnetV1 with VGGFace2 weights and MTCNN: https://github.com/timesler/facenet-pytorch
- Portrait classifier and quantized ONNX checkpoint: https://huggingface.co/ChrisBeischl/LoRA-deepfake-detection
- SigLIP classifier: https://huggingface.co/Ateeqq/ai-vs-human-image-detector

The combined detector uses the Part 1 score direction and cutoffs (portrait fake score >= 0.50 or SigLIP AI score >= 0.99). Part 1 measured 96/100 on its separate portrait benchmark. This is distinct from live authentication accuracy.

### December 6 demonstration and evidence

Obtain signed consent before collecting participant captures. Keep forms and raw biometric inputs outside Git. Submit required forms privately with the assignment. For the screenshots, capture the enrollment confirmation, a completed webcam login with visible scores, and a fake rejection with visible scores. A model-load error is an incomplete trial.

Use the same consented enrollment and fixed thresholds for the live evaluation. Record each result as observed, including incorrect accepts and rejects. For the photo and replay trials, use the instructor's assigned level names if specified. Record input medium, expected decision, actual decision, identity score, portrait score, SigLIP score, challenge result if reached, and screenshot filename. Remaining work includes camera testing across lighting conditions, collecting preliminary photo and replay results, and evaluating the challenge across participants.

AI use: ChatGPT/Codex assisted with drafting the model integration, interface, decision checks, and documentation. Preliminary physical-camera outcomes must be recorded from actual trials.

### Running the December 6 demo

On Windows, extract the project folder and double-click Run_Prototype.cmd. Use Python 3.10-3.12 (64-bit) and allow the first model download. In the existing development workspace the launcher can reuse downloaded checkpoints. A clean checkout downloads them from their published sources. Load the app in your browser on localhost, allow the camera, and use the **Log in** control. The **Trial results** panel exports numerical observations without pictures or embeddings. Keep the JSON with your test notes and record which physical presentation each trial used.

### Recorded Part 2 observations

The app was exercised through the Streamlit interface using real CPU inference. Enrollment of public benchmark test row 3000 succeeded. Its mirrored copy was accepted in saved-sample mode (cosine 0.9540, portrait fake 0.000013, SigLIP AI 0.000166). Drin's supplied DeepFakePhoto.jpg was rejected as suspected fake (0.0571, 0.002439, 0.999944 respectively). A mirrored public RDJ reference was incorrectly rejected (0.9440, 0.000005, 0.999868). Do not treat these individual trials as an accuracy estimate. In a separate landmark check an unchanged digital photo gave zero movement against the 0.12 minimum. A physical photo, screen replay and participant webcam login remain to be recorded.
