"""Word and sentence buffer operations."""


def new_buffer():
    return {"current_word": "", "sentence": "", "history": []}


def append(buf, letter):
    if isinstance(letter, str) and letter and letter not in ("Nothing", "Space"):
        buf["current_word"] += letter


def space(buf):
    word = buf["current_word"]
    if word:
        buf["history"].append(word)
        buf["sentence"] += (" " if buf["sentence"] else "") + word
        buf["current_word"] = ""
