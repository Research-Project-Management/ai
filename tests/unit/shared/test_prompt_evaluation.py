from ai.shared.prompting.evaluation import (
    PromptCase,
    evaluate_prompt,
    require_prompt_regression_pass,
)


def test_prompt_structural_evaluation_and_regression_gate() -> None:
    evaluation = evaluate_prompt(
        prompt_id="p",
        version="1",
        rendered_text="Role\n\n## Output Contract\nJSON",
        cases=(PromptCase(case_id="json", required_sections=("Role", "Output Contract")),),
    )
    require_prompt_regression_pass(evaluation)
    assert evaluation.score == 1.0
