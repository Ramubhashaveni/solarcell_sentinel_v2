"""Review-store round-trip tests against a temporary SQLite file."""
import pytest

from sentinel.review import ReviewStore


@pytest.fixture()
def store(tmp_path):
    return ReviewStore(tmp_path / "reviews.sqlite")


def test_upsert_and_counts(store):
    store.upsert("dataset-a", 101, "Confirmed error", "PCE typo", "reviewer-1")
    store.upsert("dataset-a", 102, "Interesting result", "check certification", "reviewer-1")
    store.upsert("dataset-b", 101, "Valid / expected", "", "reviewer-2")
    df = store.all("dataset-a")
    assert len(df) == 2
    assert set(df["status"]) == {"Confirmed error", "Interesting result"}
    assert store.counts("dataset-a")["Confirmed error"] == 1
    assert len(store.all("dataset-b")) == 1


def test_update_is_idempotent(store):
    store.upsert("d", 7, "Confirmed error", "first", "a")
    store.upsert("d", 7, "Needs source paper", "second", "b")
    df = store.all("d")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["status"] == "Needs source paper"
    assert row["note"] == "second"
    assert row["reviewer"] == "b"


def test_rejects_unknown_status(store):
    with pytest.raises(ValueError):
        store.upsert("d", 1, "Looks bad")


def test_delete(store):
    store.upsert("d", 1, "Confirmed error")
    store.delete("d", 1)
    assert store.all("d").empty
