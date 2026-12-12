import io, json, secrets
import streamlit as st
import torch
from decisions import challenge_result, turn_offset, verdict
from models import verification_models, combined_detector, read_photo, embedding, face_crop

st.set_page_config(page_title="Face verification | DSC 4354")
s = st.session_state
s.setdefault("log", [])
s.setdefault("key_id", 0)

def reset():
    s.key_id += 1
    s.pop("attempt", None)
    s.pop("reference", None)

def score(raw):
    photo = read_photo(io.BytesIO(raw))
    detector, encoder = verification_models()
    v = embedding(photo, detector, encoder)
    sim = torch.nn.functional.cosine_similarity(s.reference, v).item()
    p, a = combined_detector().predict(face_crop(photo, detector))
    points = detector.detect(photo, landmarks=True)[2]
    if points is None or len(points) != 1:
        raise ValueError("Need exactly one visible face.")
    verdict(sim,p,a)
    return (sim,p,a), turn_offset(points[0])

def record(attempt, result):
    s.log.append(dict(attempt, decision=result))
    s.pop("attempt", None)
    s.key_id += 1

def show(row):
    st.caption("Policy " + row.get("policy","v1"))
    st.markdown("**" + row["case"] + " / " + row["source"] + "**")
    for i, frame in enumerate(row["frames"]):
        m,p,a = frame["scores"]
        label = "Front" if not i else ("Center" if i == row.get("center_step") else f"Pose {i}")
        st.text(f"{label:6}   Match {m:.4f}   Fake {p:.6f}   AI {a:.6f}   Shift {frame['shift']:+.3f}")
    if "decision" in row:
        result = row["decision"]
        if result == "Accept":
            st.success("Accept | Live login successful")
        elif "Reject" in result:
            st.error(result)
        else:
            st.warning(result)

st.title("Face verification")
st.caption("DSC 4354  /  Local session  /  Use only with consent")
st.write("Match ≥ 0.70  ·  Portrait fake < 0.50  ·  Opposite shifts ≥ 0.12 in magnitude")
st.caption("v3.1 | Saved images also require SigLIP AI < 0.99. Webcam AI scores are advisory. Shift measures nose movement in eye-width units.")
if st.sidebar.button("Clear participant and trial history"):
    reset()
    s.log = []
    st.rerun()
if st.sidebar.button("Load models before demo"):
    verification_models()
    combined_detector()
    st.sidebar.success("Models ready")
if "reference" not in s:
    st.subheader("1  /  Enroll a participant")
    consent = st.checkbox("The participant agreed to this demonstration.",key=f"ok{s.key_id}")
    method = st.radio("Enrollment source", ["Camera","Photos"])
    if method == "Camera":
        img = st.camera_input("Look straight ahead", key=f"en{s.key_id}")
        photos = [img] if img else []
    else:
        photos = st.file_uploader("Reference photos",type=["jpg","jpeg","png","webp"],accept_multiple_files=True,key=f"ref{s.key_id}")
    if st.button("Enroll", disabled=not photos or not consent):
        try:
            det, enc = verification_models()
            vectors = [embedding(read_photo(io.BytesIO(x.getvalue())), det, enc) for x in photos]
            s.reference = torch.nn.functional.normalize(torch.stack(vectors).mean(0),dim=-1)
            s.key_id += 1
            st.rerun()
        except Exception as e:
            st.error(str(e))
else:
    st.success("Participant enrolled for this session")
    if st.sidebar.button("Change participant"):
        reset()
        st.rerun()
    st.subheader("2  /  Verify")
    if "attempt" not in s:
        source = st.radio("Input",["Webcam","Saved image"])
        capture = (st.camera_input("Capture the front view",key=f"front{s.key_id}") if source=="Webcam"
                   else st.file_uploader("Score a JPG, PNG or WebP without granting login",type=["jpg","jpeg","png","webp"],key=f"file{s.key_id}"))
        if st.button("Evaluate",disabled=capture is None):
            try:
                scores,base = score(capture.getvalue())
                row = dict(policy="v3.1",case=f"Trial {len(s.log)+1}",source=source,frames=[dict(scores=scores,shift=0)],baseline=base)
                decision = verdict(*scores, saved=source == "Saved image")
                if decision != "Accept":
                    record(row,decision)
                elif source=="Saved image":
                    record(row,"Image checks passed. No login or liveness test.")
                else:
                    row["center_step"] = secrets.choice((2, 3))
                    s.attempt = row
                st.rerun()
            except Exception as e:
                st.error(f"Incomplete trial. No login. {e}")
    else:
        row = s.attempt
        show(row)
        step = len(row["frames"])
        if st.button("Cancel challenge"):
            record(row,"Incomplete challenge")
            st.rerun()
        prompt = ("Turn to either side" if step == 1 else
                  "Face straight ahead again" if step == row["center_step"] else
                  "Turn to the side opposite your FIRST turn")
        st.subheader(f"Pose {step} of 3")
        shot = st.camera_input(prompt,key=f"turn{s.key_id}_{step}")
        if shot:
            try:
                scores,offset = score(shot.getvalue())
                row["frames"].append(dict(scores=scores,shift=offset-row["baseline"]))
                if step==3:
                    record(row,challenge_result(row["frames"], row["center_step"]))
                st.rerun()
            except Exception as e:
                record(row,"Incomplete capture")
                st.error(f"No login. {e}")
                st.button("Return to start")
if s.log:
    st.subheader(f"Last recorded trial  /  #{len(s.log)}")
    show(s.log[-1])
    with st.expander("All trials"):
        st.json(s.log)
    st.download_button("Download scores only",json.dumps(s.log,indent=2),"trials.json","application/json")
