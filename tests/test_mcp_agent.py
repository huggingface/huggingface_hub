from types import SimpleNamespace

import pytest

from huggingface_hub import Agent, ChatCompletionInputTool, ChatCompletionStreamOutput
from huggingface_hub.inference._mcp.constants import MAX_NUM_TURNS


@pytest.mark.asyncio
async def test_agent_run_stops_at_max_num_turns_when_model_keeps_calling_tools():
    """A model that always calls a tool must still hit the turn limit.

    Regression test for https://github.com/huggingface/huggingface_hub/issues/5669:
    the limit was only checked when the last message was not a tool result,
    so a tool-calling loop never stopped.
    """
    requests = 0

    async def create(**kwargs):
        nonlocal requests
        requests += 1
        if requests > MAX_NUM_TURNS + 5:
            raise RuntimeError("agent did not stop at MAX_NUM_TURNS")

        async def stream():
            yield ChatCompletionStreamOutput.parse_obj_as_instance(
                {
                    "id": "x",
                    "created": 0,
                    "model": "m",
                    "system_fingerprint": "",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": f"c{requests}",
                                        "type": "function",
                                        "function": {"name": "work", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            )

        return stream()

    async def call_tool(name, args):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    agent = Agent(model="m", servers=[], api_key="test-token")
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent.sessions = {"work": SimpleNamespace(call_tool=call_tool)}
    agent.available_tools = [
        ChatCompletionInputTool.parse_obj_as_instance(
            {"type": "function", "function": {"name": "work", "parameters": {}}}
        )
    ]

    async for _ in agent.run("hi"):
        pass

    assert requests == MAX_NUM_TURNS
    assert agent.messages[-1].get("role") == "tool"
