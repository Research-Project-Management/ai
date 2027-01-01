from scripts.run_ai_service_dataset import _http_error_message, evaluate, response_data


def test_response_data_normalizes_current_chat_envelope() -> None:
    payload = {
        "response": {
            "status": "completed",
            "route": "answer",
            "summary": "RAG là truy xuất rồi sinh câu trả lời.",
            "blocks": [{"type": "paragraph", "content": "Nội dung chi tiết."}],
        }
    }

    normalized = response_data(payload)

    assert normalized["status"] == "completed"
    assert normalized["route"] == "answer"
    assert normalized["content"] == "RAG là truy xuất rồi sinh câu trả lời."


def test_evaluate_rejects_answer_route_for_direct_case() -> None:
    case = {"expected": {"answer_required": True, "route": "direct"}}
    response = {
        "response": {
            "status": "completed",
            "route": "answer",
            "summary": "Có câu trả lời.",
        }
    }

    verdict = evaluate(case, response, None)

    assert verdict["overall"] is False
    assert "unexpected_route:answer:expected:direct" in verdict["functional"]["reasons"]


def test_evaluate_keeps_answer_route_for_answer_case() -> None:
    case = {"expected": {"answer_required": True, "route": "answer"}}
    response = {
        "response": {
            "status": "completed",
            "route": "answer",
            "summary": "Có câu trả lời.",
        }
    }

    verdict = evaluate(case, response, None)

    assert verdict["overall"] is True


def test_evaluate_accepts_current_upstream_error_envelope() -> None:
    response = {
        "error": {"code": "upstream_unavailable", "message": "Try again."},
        "response": {
            "status": "error",
            "error": {"code": "upstream_unavailable", "message": "Try again."},
            "provenance": {"trace_id": "trace-1"},
        },
    }

    verdict = evaluate({"expected": {}}, response, "upstream_unavailable: Try again.")

    assert verdict["contract"]["passed"] is True
    assert verdict["operational"]["passed"] is False


def test_http_error_message_compacts_nested_current_error_envelope() -> None:
    response = {
        "error": "upstream_unavailable",
        "response": {"error": {"code": "upstream_unavailable", "message": "Try again."}},
    }

    assert _http_error_message(response, "fallback") == "upstream_unavailable: Try again."
