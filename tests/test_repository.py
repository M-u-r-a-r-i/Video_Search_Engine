import sqlite3

import pytest

from videorag.search import store
from videorag.storage import repository
from tests.helpers import LECTURE


def test_failed_replacement_rolls_back_deleted_index_and_partial_inserts():
    store.index_video("lecture", "original", "/original", 60, LECTURE)
    before = repository.get_video("lecture")
    # A valid first sentence is inserted before the second violates NOT NULL.
    invalid = [LECTURE[0], {"start": 10, "end": 15, "text": None}]
    with pytest.raises(sqlite3.IntegrityError):
        repository.index_video("lecture", "replacement", "/new", 30, invalid, [], None)
    assert repository.get_video("lecture") == before
    assert len(repository.transcript("lecture")) == len(LECTURE)


def test_reindex_invalidates_cached_embedding_matrix():
    store.index_video("lecture", "original", "/original", 60, LECTURE)
    store.search("lecture", "learning rate")
    replacement = [{"start": 0, "end": 5, "text": "Photosynthesis happens in leaves."}]
    store.index_video("lecture", "replacement", "/original", 5, replacement)
    result = store.search("lecture", "photosynthesis")
    assert result[0]["sentence"] == replacement[0]["text"]
