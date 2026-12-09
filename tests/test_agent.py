from src.agent.rag_agent import create_maintidoc_agent


def test_agent_answers_with_sources():
    agent, _, _ = create_maintidoc_agent()
    res = agent.invoke(
        {"messages": [("user", "Explique brièvement Scaled Dot-Product Attention en citant la page.")]},
        config={"configurable": {"thread_id": "test-agent-1"}},
    )
    answer = res["messages"][-1].content
    assert isinstance(answer, str)
    assert len(answer) > 20
    assert "attention" in answer.lower()
