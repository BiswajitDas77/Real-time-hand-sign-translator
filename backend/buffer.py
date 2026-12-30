"""Word and sentence buffer operations."""


def new_buffer():
    return {"current_word": "", "sentence": "", "history": []}


def append(buf, letter):
    if isinstance(letter, str) and letter and letter not in ("Nothing", "Space"):
        buf["current_word"] += letter
