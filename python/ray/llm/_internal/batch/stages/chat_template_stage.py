"""Apply chat template stage"""

from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional, Type, Union

from ray.llm._internal.batch.stages.base import (
    StatefulStage,
    StatefulStageUDF,
)
from ray.llm._internal.batch.stages.common import maybe_convert_ndarray_to_list
from ray.llm._internal.common.utils.download_utils import (
    NodeModelDownloadable,
    download_model_files,
)


def _drop_none_keys(message: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the keys that Arrow added to a message, its content parts and tool calls.

    Arrow gives each dict in a column the keys of all others, with None. Templates
    check which keys a dict has, and some fail on `"tool_calls": None`. A None that the
    user wrote looks the same. For `content`, which is None in some messages with tool
    calls, use an empty string, since some templates need the key.
    """

    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: drop(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [drop(v) for v in value]
        return value

    if message.get("content", "") is None:
        message = {**message, "content": ""}
    return drop(message)


class ChatTemplateUDF(StatefulStageUDF):
    def __init__(
        self,
        data_column: str,
        expected_input_keys: List[str],
        model: str,
        chat_template: Optional[str] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        trust_remote_code: bool = False,
    ):
        """Initialize the ChatTemplateUDF.

        Args:
            data_column: The data column name.
            expected_input_keys: The expected input keys of the stage.
            model: The model to use for the chat template.
            chat_template: The chat template in Jinja template format. This is
                           usually not needed if the model checkpoint already contains the
                           chat template.
            chat_template_kwargs: The optional kwargs to pass apply_chat_template.
            trust_remote_code: Whether to trust remote code when loading the model.
        """
        from transformers import AutoProcessor

        super().__init__(data_column, expected_input_keys)

        # NOTE: We always use processor instead of tokenizer in this stage,
        # because tokenizers of VLM models may not have chat template attribute.
        # However, this may not be a reliable solution, because processors and
        # tokenizers are not standardized across different models.
        # Use EXCLUDE_SAFETENSORS for trust_remote_code models to ensure
        # Python config files are downloaded.
        download_mode = (
            NodeModelDownloadable.EXCLUDE_SAFETENSORS
            if trust_remote_code
            else NodeModelDownloadable.TOKENIZER_ONLY
        )
        model_path = download_model_files(
            model_id=model,
            mirror_config=None,
            download_model=download_mode,
            download_extra_files=False,
        )
        if TYPE_CHECKING:
            from transformers.processing_utils import ProcessorMixin
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase

        self.processor: Union[
            "PreTrainedTokenizerBase", "ProcessorMixin"
        ] = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        self.chat_template = chat_template
        self.chat_template_kwargs = chat_template_kwargs

    async def udf(self, batch: List[Dict[str, Any]]) -> AsyncIterator[Dict[str, Any]]:
        """Apply chat template to the given batch.

        Args:
            batch: A list of rows to send.

        Yields:
            Dict[str, Any]: A generator of rows with the chat template applied.
        """
        prompts = []
        for row in batch:
            # PyArrow cannot handle the messages with images, so Ray Data
            # will fallback to use pickle for serialization. In this case,
            # the "messages" column is already a list of dicts and does not
            # have .tolist() method.
            from_arrow = hasattr(row["messages"], "tolist")
            if from_arrow:
                conversation = row["messages"].tolist()
            else:
                conversation = row["messages"]
            # Nested lists, such as the content parts and tool calls of a message, are
            # ndarrays too. Transformers renders those as the text "<ndarray>".
            conversation = maybe_convert_ndarray_to_list(conversation)
            if from_arrow:
                conversation = [_drop_none_keys(message) for message in conversation]
            add_generation_prompt = self._should_add_generation_prompt(conversation)
            # If we don't add a generation prompt, we should continue the final message.
            continue_final_message = not add_generation_prompt
            prompts.append(
                self.processor.apply_chat_template(
                    conversation,
                    tokenize=False,
                    chat_template=self.chat_template,
                    add_generation_prompt=add_generation_prompt,
                    continue_final_message=continue_final_message,
                    **(self.chat_template_kwargs or {}),
                )
            )
        assert len(batch) == len(prompts)

        for row, prompt in zip(batch, prompts):
            yield {
                self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
                "prompt": prompt,
            }

    def _should_add_generation_prompt(self, conversation: List[Dict[str, Any]]) -> bool:
        """Determines if the generation prompt should be added for the given conversation.

        Adds the generation prompt only if the last message is from the user.
        This is useful in cases where the user provides an assistant prefill
        message.

        Args:
            conversation: The conversation to check.

        Returns:
            True if the generation prompt should be added, False otherwise.
        """
        return conversation[-1]["role"] == "user"


class ChatTemplateStage(StatefulStage):
    """A stage that applies chat template."""

    fn: Type[StatefulStageUDF] = ChatTemplateUDF

    def get_required_input_keys(self) -> Dict[str, str]:
        """The required input keys of the stage and their descriptions."""
        return {
            "messages": "A list of messages in OpenAI chat format. "
            "See https://platform.openai.com/docs/api-reference/chat/create "
            "for details."
        }
