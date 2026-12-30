import shutil
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pytest

from ray.data.block import BlockAccessor
from ray.llm._internal.batch.stages.chat_template_stage import ChatTemplateUDF
from ray.llm._internal.common.utils.download_utils import get_model_entrypoint


@pytest.fixture
def mock_tokenizer_setup():
    # As of writing, the test environment does not have TYPE_CHECKING, which
    # triggers lazy module import in transformers/__init__.py. This means the
    # mocking may not work without explicitly importing AutoProcessor, hence
    # the following import.
    from transformers import AutoProcessor  # noqa: F401

    with patch("transformers.AutoProcessor") as mock_auto_processor:
        mock_processor = MagicMock()
        mock_auto_processor.from_pretrained.return_value = mock_processor
        yield mock_processor


@pytest.mark.asyncio
async def test_chat_template_udf_basic(mock_tokenizer_setup):
    mock_tokenizer = mock_tokenizer_setup
    mock_tokenizer.apply_chat_template.return_value = "<chat>Hello AI</chat>"

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
    )

    batch = {
        "__data": [
            {
                "messages": MagicMock(
                    tolist=lambda: [{"role": "user", "content": "Hello AI"}]
                )
            }
        ]
    }

    results = []
    async for result in udf(batch):
        results.extend(result["__data"])

    assert len(results) == 1
    assert results[0]["prompt"] == "<chat>Hello AI</chat>"
    mock_tokenizer.apply_chat_template.assert_called_once()


@pytest.mark.parametrize(
    "messages",
    [
        [
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "user", "content": [{"type": "text", "text": "How are you?"}]},
        ],
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "weather", "arguments": {"city": "Paris"}}},
                    {"function": {"name": "time", "arguments": {"zone": "CET"}}},
                ],
            },
        ],
    ],
    ids=["parts", "tool_calls"],
)
@pytest.mark.asyncio
async def test_chat_template_udf_messages_from_arrow(mock_tokenizer_setup, messages):
    """The template gets the messages as they were before Ray Data stored them."""
    mock_tokenizer = mock_tokenizer_setup
    mock_tokenizer.apply_chat_template.return_value = "prompt"
    table = pa.table({"__data": [{"messages": messages}]})
    batch = BlockAccessor.for_block(table).to_batch_format("numpy")

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
    )
    async for _ in udf(batch):
        pass

    # A comparison with `==` accepts an ndarray of one item, repr doesn't.
    conversation = mock_tokenizer.apply_chat_template.call_args.args[0]
    assert repr(conversation) == repr(messages)


@pytest.mark.asyncio
async def test_chat_template_udf_content_none(mock_tokenizer_setup):
    """A message without content keeps the key, which templates need."""
    mock_tokenizer = mock_tokenizer_setup
    mock_tokenizer.apply_chat_template.return_value = "prompt"
    tool_calls = [{"function": {"name": "weather", "arguments": {"city": "Paris"}}}]
    messages = [{"role": "assistant", "content": None, "tool_calls": tool_calls}]
    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
    )
    async for _ in udf({"__data": [{"messages": np.array(messages)}]}):
        pass

    conversation = mock_tokenizer.apply_chat_template.call_args.args[0]
    assert conversation == [{**messages[0], "content": ""}]


@pytest.mark.asyncio
async def test_chat_template_udf_multiple_messages(mock_tokenizer_setup):
    mock_tokenizer = mock_tokenizer_setup
    mock_tokenizer.apply_chat_template.side_effect = [
        "<chat>Hello AI</chat>",
        "<chat>How are you?</chat>",
    ]

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
    )

    batch = {
        "__data": [
            {
                "messages": MagicMock(
                    tolist=lambda: [{"role": "user", "content": "Hello AI"}]
                )
            },
            {
                "messages": MagicMock(
                    tolist=lambda: [{"role": "user", "content": "How are you?"}],
                )
            },
        ]
    }

    results = []
    async for result in udf(batch):
        results.append(result)

    assert len(results) == 1
    assert results[0]["__data"][0]["prompt"] == "<chat>Hello AI</chat>"
    assert results[0]["__data"][1]["prompt"] == "<chat>How are you?</chat>"
    assert mock_tokenizer.apply_chat_template.call_count == 2


@pytest.mark.parametrize(
    "chat_template_kwargs, expected_prompt",
    [
        ({"enable_thinking": False}, "Answer without thinking"),
        ({"enable_thinking": True}, "<think>thinking</think>"),
        ({}, "<think>thinking</think>"),
        (
            {"enable_thinking": True, "custom_param": "test_value", "temperature": 0.7},
            "<think>thinking</think>",
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_template_udf_chat_template_kwargs(
    mock_tokenizer_setup, chat_template_kwargs, expected_prompt
):
    mock_tokenizer = mock_tokenizer_setup

    # Store captured kwargs for verification
    captured_kwargs = {}

    def side_effect_func(conversation, **kwargs):
        # Capture all kwargs for later verification
        captured_kwargs.update(kwargs)

        enable_thinking = kwargs.get("enable_thinking", True)
        if enable_thinking is False:
            return "Answer without thinking"
        else:
            return "<think>thinking</think>"

    mock_tokenizer.apply_chat_template.side_effect = side_effect_func

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
        chat_template_kwargs=chat_template_kwargs,
    )

    # Assert that the chat_template_kwargs were properly stored
    assert udf.chat_template_kwargs == chat_template_kwargs

    batch = {
        "__data": [
            {
                "messages": MagicMock(
                    tolist=lambda: [{"role": "user", "content": "Hello AI"}]
                )
            }
        ]
    }

    results = []
    async for result in udf(batch):
        results.extend(result["__data"])

    assert len(results) == 1
    assert results[0]["prompt"] == expected_prompt

    # Verify that all chat_template_kwargs were passed through to apply_chat_template
    for key, value in chat_template_kwargs.items():
        assert (
            key in captured_kwargs
        ), f"Expected kwargs key '{key}' not found in captured kwargs"
        assert (
            captured_kwargs[key] == value
        ), f"Expected '{key}': {value}, but got '{key}': {captured_kwargs[key]}"


@pytest.mark.asyncio
async def test_chat_template_udf_assistant_prefill(mock_tokenizer_setup):
    mock_tokenizer = mock_tokenizer_setup
    mock_tokenizer.apply_chat_template.side_effect = [
        "<chat>Hello AI<assistant><think>\n</chat>",
        "<chat>Hello AI</chat>",
    ]

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model="test-model",
    )

    batch = {
        "__data": [
            {
                "messages": MagicMock(
                    tolist=lambda: [
                        {"role": "user", "content": "Hello AI"},
                        {"role": "assistant", "content": "<think>\n"},
                    ]
                ),
            },
            {
                "messages": MagicMock(
                    tolist=lambda: [{"role": "user", "content": "How are you?"}],
                )
            },
        ]
    }

    results = []
    async for result in udf(batch):
        results.extend(result["__data"])

    assert len(results) == 2
    assert mock_tokenizer.apply_chat_template.call_count == 2
    assert results[0]["prompt"] == "<chat>Hello AI<assistant><think>\n</chat>"
    assert results[1]["prompt"] == "<chat>Hello AI</chat>"
    # check if kwargs were set properly
    call_args_list = mock_tokenizer.apply_chat_template.call_args_list
    args1, kwargs1 = call_args_list[0]
    assert not kwargs1.get("add_generation_prompt")
    assert kwargs1.get("continue_final_message")
    _, kwargs2 = call_args_list[1]
    assert kwargs2.get("add_generation_prompt")
    assert not kwargs2.get("continue_final_message")


def test_trust_remote_code(model_internlm2_1_8b):
    model_entry = get_model_entrypoint(model_internlm2_1_8b)
    if model_entry != model_internlm2_1_8b:
        shutil.rmtree(model_entry, ignore_errors=True)

    udf = ChatTemplateUDF(
        data_column="__data",
        expected_input_keys=["messages"],
        model=model_internlm2_1_8b,
        trust_remote_code=True,
    )
    assert udf.processor is not None


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
