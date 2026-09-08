"""Tests for LMHandler using MockLM (no real LM required)."""

import asyncio

from rlm.clients.base_lm import BaseLM
from rlm.core.comms_utils import LMRequest, send_lm_request, send_lm_request_batched
from rlm.core.lm_handler import LMHandler
from rlm.core.types import LMCallResult, ModelUsageSummary, UsageSummary
from tests.mock_lm import MockLM


def test_lm_handler_single_request():
    """Single prompt request returns success and echo-style content."""
    mock = MockLM(responses=["hello back"])
    with LMHandler(client=mock) as handler:
        request = LMRequest(prompt="hello")
        response = send_lm_request(handler.address, request)
    assert response.success
    assert response.chat_completion is not None
    assert response.chat_completion.response == "hello back"


def test_lm_handler_batched_request():
    """Batched prompts return one response per prompt in order."""
    responses = [f"r{i}" for i in range(5)]
    mock = MockLM(responses=responses)
    with LMHandler(client=mock, batch_max_concurrent=3) as handler:
        prompts = [f"prompt-{i}" for i in range(5)]
        result = send_lm_request_batched(handler.address, prompts)
    assert len(result) == 5
    for i, resp in enumerate(result):
        assert resp.success, resp.error
        assert resp.chat_completion is not None
        assert resp.chat_completion.response == f"r{i}"


def test_lm_handler_batched_partial_failure():
    """One failing call returns an error for that slot; the rest still succeed."""

    def response_fn(prompt):
        if prompt == "prompt-1":
            raise RuntimeError("boom")
        return f"ok {prompt}"

    mock = MockLM(response_fn=response_fn)
    with LMHandler(client=mock, batch_max_concurrent=3) as handler:
        prompts = ["prompt-0", "prompt-1", "prompt-2"]
        result = send_lm_request_batched(handler.address, prompts)

    assert len(result) == 3
    assert result[0].success
    assert result[0].chat_completion.response == "ok prompt-0"
    assert not result[1].success
    assert "boom" in result[1].error
    assert result[2].success
    assert result[2].chat_completion.response == "ok prompt-2"


def test_lm_handler_batched_many_prompts_semaphore_cap():
    """Many prompts complete successfully with semaphore limiting concurrency."""
    # 50 prompts, max 4 concurrent: should still all complete
    count = 50
    responses = [f"resp-{i}" for i in range(count)]
    mock = MockLM(responses=responses)
    with LMHandler(client=mock, batch_max_concurrent=4) as handler:
        prompts = [f"p-{i}" for i in range(count)]
        result = send_lm_request_batched(handler.address, prompts)
    assert len(result) == count
    for i, resp in enumerate(result):
        assert resp.success, (i, resp.error)
        assert resp.chat_completion.response == f"resp-{i}"


class _PerCallUsageLM(BaseLM):
    """Client whose every call reports a different usage, and which accumulates
    those usages the way the real clients' ``get_usage_summary`` does.

    Output tokens are derived from the prompt, so a batch can be checked
    prompt-by-prompt: under the old ``get_last_usage()`` accounting every
    completion in a batch got whichever call finished last.
    """

    def __init__(self, model_name: str = "per-call-model"):
        super().__init__(model_name=model_name)
        self.total_calls = 0
        self.total_input = 0
        self.total_output = 0

    @staticmethod
    def _tokens(prompt: str) -> tuple[int, int]:
        n = int(prompt.rsplit("-", 1)[1])
        return 100 + n, 1000 * (n + 1)

    def completion(self, prompt):
        input_tokens, output_tokens = self._tokens(prompt)
        self.total_calls += 1
        self.total_input += input_tokens
        self.total_output += output_tokens
        return LMCallResult(
            content=f"answer to {prompt}",
            usage=ModelUsageSummary(
                total_calls=1,
                total_input_tokens=input_tokens,
                total_output_tokens=output_tokens,
            ),
        )

    async def acompletion(self, prompt):
        # Yield control so the three calls really do interleave under gather.
        await asyncio.sleep(0.01 * (3 - int(prompt.rsplit("-", 1)[1])))
        return self.completion(prompt)

    def get_usage_summary(self) -> UsageSummary:
        return UsageSummary(
            model_usage_summaries={
                self.model_name: ModelUsageSummary(
                    total_calls=self.total_calls,
                    total_input_tokens=self.total_input,
                    total_output_tokens=self.total_output,
                )
            }
        )


def test_lm_handler_batched_usage_is_per_call():
    """Each batched completion carries its own call's usage, and the batch's
    recorded usage sums to the client's accumulated total."""
    client = _PerCallUsageLM()
    with LMHandler(client=client, batch_max_concurrent=3) as handler:
        prompts = ["prompt-0", "prompt-1", "prompt-2"]
        result = send_lm_request_batched(handler.address, prompts)

    assert len(result) == 3
    recorded = []
    for prompt, resp in zip(prompts, result, strict=True):
        assert resp.success, resp.error
        usage = resp.chat_completion.usage_summary
        expected_input, expected_output = _PerCallUsageLM._tokens(prompt)
        assert usage.total_input_tokens == expected_input
        assert usage.total_output_tokens == expected_output
        recorded.append(usage.total_output_tokens)

    # Three distinct values, not one value copied three times.
    assert len(set(recorded)) == 3
    total = client.get_usage_summary()
    assert sum(recorded) == total.total_output_tokens
    assert (
        sum(r.chat_completion.usage_summary.total_input_tokens for r in result)
        == total.total_input_tokens
    )
