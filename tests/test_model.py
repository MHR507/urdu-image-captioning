import pytest

from src.model import get_urdu_token_id


class DummyTokenizer:
    lang_code_to_id = {"ur_PK": 250004}


def test_get_urdu_token_id():
    assert get_urdu_token_id(DummyTokenizer()) == 250004


def test_get_urdu_token_id_requires_urdu():
    class NoUrdu:
        lang_code_to_id = {}

    with pytest.raises(ValueError):
        get_urdu_token_id(NoUrdu())
