from ai.orchestrator.prompting.answer import format_active_space_line


def test_personal_space_is_never_rendered_as_project() -> None:
    assert (
        format_active_space_line({"space_id": "personal-1", "space_type": "personal"})
        == "Active Flux space: Personal (personal-1)."
    )


def test_project_space_uses_verified_space_type() -> None:
    assert (
        format_active_space_line(
            {"space_id": "space-1", "space_type": "project", "project_name": "EASE"}
        )
        == "Active Flux space: Project — EASE (space-1)."
    )
