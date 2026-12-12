"""Decision thresholds for the classroom prototype."""
from math import isfinite

MATCH = 0.70
PORTRAIT_FAKE = 0.50
GENERAL_AI = 0.99

# High AI scores previously flagged genuine webcam captures. Gate saved files only.
def verdict(similarity, portrait, general, *, saved=False):
    if not all(isfinite(x) for x in (similarity, portrait, general)):
        raise ValueError("Model output was invalid. Retry with a new capture.")
    if portrait >= PORTRAIT_FAKE:
        return "Reject (suspected fake or spoof: portrait detector)"
    if saved and general >= GENERAL_AI:
        return "Reject (suspected synthetic image: SigLIP AI >= 0.99)"
    if similarity < MATCH:
        return "Reject (wrong person)"
    return "Accept"

def turn_offset(points):
    left, right, nose = points[:3]
    span = right[0] - left[0]
    if span <= 1:
        raise ValueError("Could not measure both eyes.")
    offset = float((nose[0] - (left[0] + right[0]) / 2) / span)
    if not isfinite(offset):
        raise ValueError("Could not measure the head turn.")
    return offset


def finish(first, second, d1, d2):
    for i, scores in enumerate((first, second), 1):
        decision = verdict(*scores)
        if decision != "Accept":
            return f"Frame {i}: {decision}"
    if not all(isfinite(d) for d in (d1,d2)):
        raise ValueError("Invalid movement")
    if d1*d2 >= 0 or min(abs(d1),abs(d2)) < .12:
        return "Reject (liveness: missing opposite turns)"
    return "Accept"


def challenge_result(frames, center_step):
    """Check each requested pose, including the randomly placed forward pose."""
    if center_step not in (2, 3) or len(frames) != 4:
        raise ValueError("Incomplete challenge")
    for frame in frames:
        result = verdict(*frame["scores"])
        if result != "Accept":
            return result
        if not isfinite(frame["shift"]):
            raise ValueError("Invalid movement")
    first, other = frames[1], frames[5-center_step]
    result = finish(first["scores"], other["scores"], first["shift"], other["shift"])
    if result != "Accept" or abs(frames[center_step]["shift"]) >= .12:
        return "Reject (suspected fake or spoof: liveness sequence failed)"
    return "Accept"
