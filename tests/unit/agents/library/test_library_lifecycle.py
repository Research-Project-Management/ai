"""Contract tests for the Library item lifecycle."""

import pytest

from ai.agents.library.workflow.lifecycle import (
    InvalidLibraryTransition,
    advance_item_state,
)


def test_library_lifecycle_accepts_import_and_restore_paths() -> None:
    assert advance_item_state(None, "candidate") == "candidate"
    assert advance_item_state("candidate", "importing") == "importing"
    assert advance_item_state("importing", "normalized") == "normalized"
    assert advance_item_state("normalized", "identified") == "identified"
    assert advance_item_state("identified", "persisted") == "persisted"
    assert advance_item_state("persisted", "trashed") == "trashed"
    assert advance_item_state("trashed", "restored") == "restored"


def test_library_lifecycle_rejects_skipping_identity_and_persistence() -> None:
    with pytest.raises(InvalidLibraryTransition):
        advance_item_state("candidate", "indexed")

    with pytest.raises(InvalidLibraryTransition):
        advance_item_state("trashed", "persisted")
