import buffer as ops


def test_new_buffer_is_empty():
    assert ops.new_buffer() == {"current_word": "", "sentence": "", "history": []}


def test_append_adds_letter():
    buf = ops.new_buffer()
    ops.append(buf, "A")
    ops.append(buf, "B")
    assert buf["current_word"] == "AB"


def test_append_ignores_placeholders_and_non_strings():
    buf = ops.new_buffer()
    for value in ("Nothing", "Space", "", None, 5):
        ops.append(buf, value)
    assert buf["current_word"] == ""


def test_space_builds_sentence():
    buf = ops.new_buffer()
    for word in ("HI", "THERE"):
        ops.append(buf, word)
        ops.space(buf)
    ops.space(buf)
    assert buf["sentence"] == "HI THERE"
    assert buf["history"] == ["HI", "THERE"]
