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
