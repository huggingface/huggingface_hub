# coding=utf-8
# Copyright 2023-present, the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contains tests for AsyncInferenceClient.

Tests are run directly with pytest instead of unittest.TestCase as it's much easier to run with asyncio.

Not all tasks are tested. We extensively test `text_generation` method since it's the most complex one (has different
return types + uses streaming requests on demand). Tests are mostly duplicates from test_inference_text_generation.py`.

For completeness we also run a test on a simple task (`test_async_sentence_similarity`) and assume all other tasks
work as well.
"""

import asyncio
import inspect
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx2
import numpy as np
import pytest

import huggingface_hub.inference._common
from huggingface_hub import (
    AsyncInferenceClient,
    ChatCompletionOutput,
    ChatCompletionOutputComplete,
    ChatCompletionOutputMessage,
    ChatCompletionOutputUsage,
    ChatCompletionStreamOutput,
    InferenceClient,
    InferenceTimeoutError,
    TextGenerationOutputPrefillToken,
)
from huggingface_hub.inference._common import ValidationError as TextGenerationValidationError
from huggingface_hub.inference._common import _get_unsupported_text_generation_kwargs

from .test_inference_client import CHAT_COMPLETE_NON_TGI_MODEL, CHAT_COMPLETION_MESSAGES, CHAT_COMPLETION_MODEL


pytestmark = pytest.mark.inference


@pytest.fixture(autouse=True)
def patch_non_tgi_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(huggingface_hub.inference._common, "_UNSUPPORTED_TEXT_GENERATION_KWARGS", {})


@pytest.fixture
def tgi_client() -> AsyncInferenceClient:
    return AsyncInferenceClient(model="openai-community/gpt2")


@pytest.mark.asyncio
@pytest.mark.production
@pytest.mark.skip("Temporary skipping this test")
async def test_async_generate_no_details(tgi_client: AsyncInferenceClient) -> None:
    response = await tgi_client.text_generation("test", details=False, max_new_tokens=1)
    assert isinstance(response, str)
    assert response == "."


@pytest.mark.asyncio
@pytest.mark.production
@pytest.mark.skip("Temporary skipping this test")
async def test_async_generate_with_details(tgi_client: AsyncInferenceClient) -> None:
    response = await tgi_client.text_generation("test", details=True, max_new_tokens=1, decoder_input_details=True)

    assert response.generated_text == "."
    assert response.details.finish_reason == "length"
    assert response.details.generated_tokens == 1
    assert response.details.seed is None
    assert len(response.details.prefill) == 1
    assert response.details.prefill[0] == TextGenerationOutputPrefillToken(id=9288, logprob=None, text="test")
    assert len(response.details.tokens) == 1
    assert response.details.tokens[0].id == 13
    assert response.details.tokens[0].text == "."
    assert not response.details.tokens[0].special


@pytest.mark.asyncio
@pytest.mark.production
@pytest.mark.skip("Temporary skipping this test")
async def test_async_generate_best_of(tgi_client: AsyncInferenceClient) -> None:
    response = await tgi_client.text_generation(
        "test", max_new_tokens=1, best_of=2, do_sample=True, decoder_input_details=True, details=True
    )

    assert response.details.seed is not None
    assert response.details.best_of_sequences is not None
    assert len(response.details.best_of_sequences) == 1
    assert response.details.best_of_sequences[0].seed is not None


@pytest.mark.asyncio
@pytest.mark.production
@pytest.mark.skip("Temporary skipping this test")
async def test_async_generate_validation_error(tgi_client: AsyncInferenceClient) -> None:
    with pytest.raises(TextGenerationValidationError):
        await tgi_client.text_generation("test", max_new_tokens=10_000)


@pytest.mark.asyncio
@pytest.mark.skip("skipping this test, as InferenceAPI seems to not throw an error when sending unsupported params")
async def test_async_generate_non_tgi_endpoint(tgi_client: AsyncInferenceClient) -> None:
    text = await tgi_client.text_generation("0 1 2", model="gpt2", max_new_tokens=10)
    assert text == " 3 4 5 6 7 8 9 10 11 12"
    assert _get_unsupported_text_generation_kwargs("gpt2") == ["details", "stop", "watermark", "decoder_input_details"]

    # Watermark is ignored (+ warning)
    with pytest.warns(UserWarning):
        await tgi_client.text_generation("4 5 6", model="gpt2", max_new_tokens=10, watermark=True)

    # Return as detail even if details=True (+ warning)
    with pytest.warns(UserWarning):
        text = await tgi_client.text_generation("0 1 2", model="gpt2", max_new_tokens=10, details=True)
    assert isinstance(text, str)

    # Return as stream raises error
    with pytest.raises(ValueError):
        await tgi_client.text_generation("0 1 2", model="gpt2", max_new_tokens=10, stream=True)


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_generate_stream_no_details(tgi_client: AsyncInferenceClient) -> None:
    responses = [
        response async for response in await tgi_client.text_generation("test", max_new_tokens=1, stream=True)
    ]

    assert len(responses) == 1
    response = responses[0]

    assert isinstance(response, str)
    assert response == "."


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_generate_stream_with_details(tgi_client: AsyncInferenceClient) -> None:
    responses = [
        response
        async for response in await tgi_client.text_generation("test", max_new_tokens=1, stream=True, details=True)
    ]

    assert len(responses) == 1
    response = responses[0]

    assert response.generated_text == "."
    assert response.details.finish_reason == "length"
    assert response.details.generated_tokens == 1
    assert response.details.seed is None


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_chat_completion_no_stream() -> None:
    async_client = AsyncInferenceClient(model=CHAT_COMPLETION_MODEL)
    output = await async_client.chat_completion(CHAT_COMPLETION_MESSAGES, max_tokens=10)
    assert isinstance(output.created, int)
    assert output == ChatCompletionOutput(
        id="",
        model="HuggingFaceH4/zephyr-7b-beta",
        system_fingerprint="3.0.1-sha-bb9095a",
        usage=ChatCompletionOutputUsage(completion_tokens=10, prompt_tokens=46, total_tokens=56),
        choices=[
            ChatCompletionOutputComplete(
                finish_reason="length",
                index=0,
                message=ChatCompletionOutputMessage(
                    content="Deep learning is a subfield of machine learning that",
                    role="assistant",
                ),
            )
        ],
        created=output.created,
    )


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_chat_completion_not_tgi_no_stream() -> None:
    async_client = AsyncInferenceClient(model=CHAT_COMPLETE_NON_TGI_MODEL)
    output = await async_client.chat_completion(CHAT_COMPLETION_MESSAGES, max_tokens=10)
    assert isinstance(output.created, int)
    assert output == ChatCompletionOutput(
        choices=[
            ChatCompletionOutputComplete(
                finish_reason="length",
                index=0,
                message=ChatCompletionOutputMessage(
                    role="assistant", content="Deep learning isn't even an algorithm though.", tool_calls=None
                ),
                logprobs=None,
            )
        ],
        created=1737562613,
        id="",
        model="microsoft/DialoGPT-small",
        system_fingerprint="3.0.1-sha-bb9095a",
        usage=ChatCompletionOutputUsage(completion_tokens=10, prompt_tokens=13, total_tokens=23),
    )


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_chat_completion_with_stream() -> None:
    async_client = AsyncInferenceClient(model=CHAT_COMPLETION_MODEL)
    output = await async_client.chat_completion(CHAT_COMPLETION_MESSAGES, max_tokens=10, stream=True)

    all_items = []
    generated_text = ""
    async for item in output:
        all_items.append(item)
        assert isinstance(item, ChatCompletionStreamOutput)
        assert len(item.choices) == 1
        if item.choices[0].delta.content is not None:
            generated_text += item.choices[0].delta.content

    assert len(all_items) > 0
    last_item = all_items[-1]
    assert last_item.choices[0].finish_reason == "length"


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_async_sentence_similarity() -> None:
    async_client = AsyncInferenceClient(model="sentence-transformers/all-MiniLM-L6-v2")
    scores = await async_client.sentence_similarity(
        "Machine learning is so easy.",
        other_sentences=[
            "Deep learning is so straightforward.",
            "This is so difficult, like rocket science.",
            "I can't believe how much I struggled with this.",
        ],
    )
    assert scores == [0.7785724997520447, 0.45876249670982362, 0.29062220454216003]


@pytest.mark.asyncio
async def test_async_feature_extraction_accepts_list_inputs() -> None:
    helper = MagicMock()
    helper.prepare_request.return_value = MagicMock()
    helper.get_response.return_value = [[1.0, 2.0], [3.0, 4.0]]
    async_client = AsyncInferenceClient(model="sentence-transformers/all-MiniLM-L6-v2")

    with (
        patch("huggingface_hub.inference._generated._async_client.get_provider_helper", return_value=helper),
        patch.object(AsyncInferenceClient, "_inner_post", AsyncMock(return_value=b"ignored")),
    ):
        embedding = await async_client.feature_extraction(["Hi, who are you?", "How are you?"])

    helper.prepare_request.assert_called_once()
    assert helper.prepare_request.call_args.kwargs["inputs"] == ["Hi, who are you?", "How are you?"]
    np.testing.assert_array_equal(embedding, np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"))


def test_sync_vs_async_signatures() -> None:
    client = InferenceClient()
    async_client = AsyncInferenceClient()

    # Some methods have to be tested separately.
    special_methods = ["post", "text_generation", "chat_completion"]

    # Post: this is not automatically tested. No need to test its signature separately.

    # text-generation/chat-completion: return types change from Iterable to AsyncStream.
    # Input parameters remain the same.
    for name in ["text_generation", "chat_completion"]:
        sync_method = getattr(client, name)
        assert not inspect.iscoroutinefunction(sync_method)
        async_method = getattr(async_client, name)
        assert inspect.iscoroutinefunction(async_method)

        sync_sig = inspect.signature(sync_method)
        async_sig = inspect.signature(async_method)
        assert sync_sig.parameters == async_sig.parameters
        assert sync_sig.return_annotation != async_sig.return_annotation

    # Check that all methods are consistent between InferenceClient and AsyncInferenceClient
    for name in dir(client):
        if not inspect.ismethod(getattr(client, name)):  # not a method
            continue
        if name.startswith("_"):  # not public method
            continue
        if name in special_methods:  # tested separately
            continue

        # Check that the sync method is not async
        sync_method = getattr(client, name)
        assert not inspect.iscoroutinefunction(sync_method)

        # Check that the async method is async
        async_method = getattr(async_client, name)
        # Since some methods are decorated with @_deprecate_arguments, we need to unwrap the async method to get the actual coroutine function
        # TODO: Remove this once the @_deprecate_arguments decorator is removed from the AsyncInferenceClient methods.
        assert inspect.iscoroutinefunction(inspect.unwrap(async_method))

        # Check that expected inputs and outputs are the same
        sync_sig = inspect.signature(sync_method)
        async_sig = inspect.signature(async_method)
        assert sync_sig.parameters == async_sig.parameters
        assert sync_sig.return_annotation == async_sig.return_annotation


@pytest.mark.asyncio
async def test_async_generate_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _mock_client_post(*args, **kwargs):
        raise httpx2.ReadTimeout("timed out")

    def mock_check_supported_task(*args, **kwargs):
        return None

    monkeypatch.setattr(
        "huggingface_hub.inference._providers.hf_inference._check_supported_task", mock_check_supported_task
    )
    client = AsyncInferenceClient(timeout=1)
    client._async_client = Mock(post=_mock_client_post)
    with pytest.raises(InferenceTimeoutError):
        await client.text_generation("test")


class CustomException(Exception):
    """Mock any exception that could happen while making a POST request."""


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_openai_compatibility_base_url_and_api_key():
    client = AsyncInferenceClient(
        base_url="https://api-inference.huggingface.co/models/meta-llama/Meta-Llama-3-8B-Instruct",
        api_key="my-api-key",
    )
    output = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Count to 10"},
        ],
        stream=False,
        max_tokens=1024,
    )
    assert "1, 2, 3, 4, 5, 6, 7, 8, 9, 10" in output.choices[0].message.content


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_openai_compatibility_without_base_url():
    client = AsyncInferenceClient()
    output = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Count to 10"},
        ],
        stream=False,
        max_tokens=1024,
    )
    assert "1, 2, 3, 4, 5, 6, 7, 8, 9, 10" in output.choices[0].message.content


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_openai_compatibility_with_stream_true():
    client = AsyncInferenceClient()
    output = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Count to 10"},
        ],
        stream=True,
        max_tokens=1024,
    )

    chunked_text = [
        chunk.choices[0].delta.content async for chunk in output if chunk.choices[0].delta.content is not None
    ]
    assert len(chunked_text) == 35
    output_text = "".join(chunked_text)
    assert "1, 2, 3, 4, 5, 6, 7, 8, 9, 10" in output_text


@pytest.mark.skip("Temporary skipping this test")
@pytest.mark.asyncio
@pytest.mark.production
async def test_http_session_correctly_closed() -> None:
    """
    Regression test for #2493.
    Async client should close the HTTP session after the request is done.
    This is always done except for streamed responses if the stream is not fully consumed.
    Fixed by keeping a list of sessions and closing them all when deleting the client.

    See https://github.com/huggingface/huggingface_hub/issues/2493.
    """

    client = AsyncInferenceClient("meta-llama/Meta-Llama-3.1-8B-Instruct")
    kwargs = {"prompt": "Hi", "stream": True, "max_new_tokens": 1}

    # Test create session + close it + check correctly unregistered
    await client.text_generation(**kwargs)
    assert len(client._sessions) == 1
    await list(client._sessions)[0].close()
    assert len(client._sessions) == 0

    # Test create multiple sessions + close AsyncInferenceClient + check correctly unregistered
    await client.text_generation(**kwargs)
    await client.text_generation(**kwargs)
    await client.text_generation(**kwargs)

    assert len(client._sessions) == 3
    await client.close()
    assert len(client._sessions) == 0


@pytest.mark.asyncio
async def test_use_async_with_inference_client():
    with patch("huggingface_hub.AsyncInferenceClient.close") as mock_close:
        async with AsyncInferenceClient():
            pass
    mock_close.assert_called_once()


@pytest.mark.asyncio
async def test_async_stream_transport_close():
    read_started = asyncio.Event()
    release_read = asyncio.Event()

    async def mock_lines():
        read_started.set()
        await release_read.wait()
        yield "data: [DONE]"

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock()

    raw_stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    stream = huggingface_hub.inference._common._async_stream_chat_completion_response(raw_stream)

    async def consume():
        async for chunk in stream:
            pass

    consumer = asyncio.create_task(consume())

    try:
        await asyncio.wait_for(read_started.wait(), timeout=5)

        await stream.close()
        response.aclose.assert_awaited()

    finally:
        release_read.set()
        await asyncio.wait_for(consumer, timeout=5)
        await raw_stream.close()


@pytest.mark.asyncio
async def test_async_stream_close_interrupts_read():
    read_started = asyncio.Event()
    connection_closed = asyncio.Event()

    async def mock_lines():
        read_started.set()
        await connection_closed.wait()
        raise httpx2.ReadError("Connection closed")

        # Makes this function an async generator.
        yield ""

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock(side_effect=connection_closed.set)

    raw_stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    stream = huggingface_hub.inference._common._async_stream_chat_completion_response(raw_stream)

    async def consume():
        async for chunk in stream:
            pass

    consumer = asyncio.create_task(consume())

    try:
        await asyncio.wait_for(read_started.wait(), timeout=5)

        await stream.close()

        await asyncio.wait_for(consumer, timeout=5)

        assert connection_closed.is_set()

    finally:
        if not consumer.done():
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)

        await raw_stream.close()


@pytest.mark.asyncio
async def test_async_stream_unexpected_read_error():
    async def mock_lines():
        if True:
            raise httpx2.ReadError("Network failure")
        yield ""

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock()

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    with pytest.raises(httpx2.ReadError, match="Network failure"):
        async for _ in stream:
            pass

    response.aclose.assert_awaited()


@pytest.mark.asyncio
async def test_async_stream_closes_on_done():
    async def mock_lines():
        yield "data: [DONE]"

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock()

    raw_stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    stream = huggingface_hub.inference._common._async_stream_chat_completion_response(raw_stream)

    output = [chunk async for chunk in stream]

    assert output == []
    response.aclose.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat_completion", "text_generation"])
async def test_async_stream_public_api_close(method):
    read_started = asyncio.Event()
    connection_closed = asyncio.Event()

    async def mock_lines():
        read_started.set()
        await connection_closed.wait()

        raise httpx2.ReadError("Connection closed")
        yield ""

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock(side_effect=connection_closed.set)

    client = AsyncInferenceClient(
        model="http://localhost:8000",
        token="test-token",
    )

    raw_stream = huggingface_hub.inference._common._async_yield_from(client, response)

    with patch.object(
        client,
        "_inner_post",
        AsyncMock(return_value=raw_stream),
    ):
        if method == "chat_completion":
            stream = await client.chat_completion(
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
            )
        else:
            stream = await client.text_generation("Hello", stream=True)

        async def consume():
            return [chunk async for chunk in stream]

        consumer = asyncio.create_task(consume())

        try:
            await asyncio.wait_for(read_started.wait(), timeout=5)

            await stream.close()

            result = await asyncio.wait_for(consumer, timeout=5)

            assert result == []
            response.aclose.assert_awaited()

        finally:
            if not consumer.done():
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)

            await raw_stream.close()
            await client.close()


@pytest.mark.asyncio
async def test_async_stream_close_before_iteration():
    response = MagicMock()
    response.is_closed = False
    response.aclose = AsyncMock()

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    await stream.close()

    response.aclose.assert_awaited_once()

    assert [line async for line in stream] == []
    response.aiter_lines.assert_not_called()


@pytest.mark.asyncio
async def test_async_stream_repeated_close():
    response = MagicMock()
    response.is_closed = False
    response.aclose = AsyncMock()

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    await stream.close()
    await stream.close()
    await stream.close()

    response.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_stream_aclose_compatibility():
    async def mock_lines():
        yield "first"
        yield "second"

    response = MagicMock()
    response.is_closed = False
    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock()

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    assert await anext(stream) == "first"

    await stream.aclose()

    response.aclose.assert_awaited_once()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_async_stream_concurrent_close():
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def close_response():
        close_started.set()
        await release_close.wait()

    response = MagicMock()
    response.is_closed = False
    response.aclose = AsyncMock(side_effect=close_response)

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    first = asyncio.create_task(stream.close())
    await asyncio.wait_for(close_started.wait(), timeout=5)

    second = asyncio.create_task(stream.close())

    try:
        await asyncio.sleep(0)
        assert not second.done()
    finally:
        release_close.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    response.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_stream_finalizes_generator():
    finalized = asyncio.Event()

    async def iterate():
        try:
            yield "first"
            yield "second"
        finally:
            finalized.set()

    close_callback = AsyncMock()

    stream = huggingface_hub.inference._common.AsyncStream(iterate(), close_callback)

    assert await anext(stream) == "first"

    await stream.close()

    assert finalized.is_set()
    close_callback.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_stream_closes_response_once():
    response = MagicMock()
    response.is_closed = False

    async def close_response():
        response.is_closed = True

    async def mock_lines():
        yield "first"
        yield "second"

    response.aiter_lines.side_effect = mock_lines
    response.aclose = AsyncMock(side_effect=close_response)

    stream = huggingface_hub.inference._common._async_yield_from(MagicMock(), response)

    assert await anext(stream) == "first"

    await stream.close()
    await stream.close()

    response.aclose.assert_awaited_once()
    assert response.is_closed
