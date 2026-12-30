import buffer as ops


def test_new_buffer_is_empty():
    assert ops.new_buffer() == {"current_word": "", "sentence": "", "history": []}
