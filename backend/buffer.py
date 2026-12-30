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


def backspace(buf):
    if buf["current_word"]:
        buf["current_word"] = buf["current_word"][:-1]
    elif buf["history"]:
        last = buf["history"].pop()
        words = buf["sentence"].rsplit(" ", 1)
        buf["sentence"] = words[0] if len(words) > 1 else ""
        buf["current_word"] = last[:-1]  # restore minus one char


def clear(buf):
    buf.update(new_buffer())
