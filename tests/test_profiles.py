"""Finished pieces stay as good as they were (see profiles.py)."""
import json

import pytest
from profiles import BOOK, profile, slipped

GOOD = json.loads(BOOK.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", GOOD)
def test_a_finished_piece_keeps_its_profile(name):
    assert slipped(profile(name), GOOD[name]) == {}


def test_a_change_you_can_see_is_noticed():
    """Half the form inside the shapes is too much for every piece, and no piece could pass for another."""
    for name, good in GOOD.items():
        assert "detail" in slipped(good | {"detail": good["detail"] / 2}, good), name
        assert all(slipped(other, good) for q, other in GOOD.items() if q != name), name
