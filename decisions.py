"""Decision thresholds for the classroom prototype."""
from math import isfinite

MATCH = 0.70
PORTRAIT_FAKE = 0.50
GENERAL_AI = 0.99

def verdict(similarity, portrait, general):
    if not all(isfinite(x) for x in (similarity, portrait, general)):
        raise ValueError("Model output was invalid. Retry with a new capture.")
    if portrait >= PORTRAIT_FAKE or general >= GENERAL_AI:
        return "Reject (suspected fake or spoof)"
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

