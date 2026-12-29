import asyncio
from types import SimpleNamespace

import pytest


pytest.importorskip("mcp")

from mcp.types import CallToolResult, TextContent  # noqa: E402

from huggingface_hub import Agent, ChatCompletionInputTool, ChatCompletionStreamOutput  # noqa: E402
from huggingface_hub.inference._mcp.constants import MAX_NUM_TURNS  # noqa: E402


def test_agent_run_stops_at_max_num_turns_when_model_keeps_calling_tools():
    requests = 0

    async def create(**kwargs):
        nonlocal requests
        requests += 1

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
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    async def main():
        agent = Agent(model="m", servers=[], api_key="test")
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        agent.sessions = {"work": SimpleNamespace(call_tool=call_tool)}
        agent.available_tools = [
            ChatCompletionInputTool.parse_obj_as_instance(
                {"type": "function", "function": {"name": "work", "parameters": {}}}
            )
        ]
        async for _ in agent.run("hi"):
            pass

    asyncio.run(main())

    assert requests == MAX_NUM_TURNS
