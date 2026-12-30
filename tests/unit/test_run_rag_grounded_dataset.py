from scripts.run_rag_grounded_dataset import response_data


def test_response_data_normalizes_current_chat_envelope() -> None:
    payload = {
        "response": {
            "status": "completed",
            "route": "rag_agent",
            "summary": "Có bằng chứng.",
            "citations": [{"source_id": "paper-rag"}],
            "blocks": [{"type": "paragraph", "content": "Nội dung."}],
        }
    }

    normalized = response_data(payload)

    assert normalized["status"] == "completed"
    assert normalized["route"] == "rag_agent"
    assert normalized["content"] == "Có bằng chứng."
    assert normalized["citations"] == [{"source_id": "paper-rag"}]
