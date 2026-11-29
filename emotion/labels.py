EMOTIONS = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")
NUM_CLASSES = len(EMOTIONS)

RAFDB_LABELS = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "anger",
    7: "neutral",
}

EXPW_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

_ALIASES = {
    "happiness": "happy",
    "angry": "anger",
    "sadness": "sad",
    "surprised": "surprise",
    "disgusted": "disgust",
    "fearful": "fear",
}


def normalize_label(name: str) -> int | None:
    """Emotion name to index; contempt gives None, unknown names raise KeyError."""
    key = name.strip().lower()
    if key == "contempt":
        return None
    key = _ALIASES.get(key, key)
    if key not in EMOTIONS:
        raise KeyError(name)
    return EMOTIONS.index(key)
