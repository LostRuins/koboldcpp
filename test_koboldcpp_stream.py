import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

import koboldcpp


class ReasoningStreamTests(unittest.TestCase):
    def stream(self, chunks, template, tools=False):
        handler = Mock(send_oai_sse_event=AsyncMock())
        backend = Mock()
        backend.batch_generate_has_finished.side_effect = [False] * len(chunks) + [True]
        backend.batch_generate_stream_count.side_effect = [*range(1, len(chunks) + 1), len(chunks)]
        backend.batch_generate_new_token.side_effect = [s.encode() for s in chunks]
        backend.batch_generate_result.return_value = Mock(status=1, stopreason=1, prompt_tokens=5)
        params = {
            "_batch_request_id": 0,
            "already_started_thinking": True,
            "using_openai_tools": tools,
            "_jinja_tool_formatting_used": tools,
        }
        state = patch.multiple(
            koboldcpp, handle=backend, cached_chat_template=template, currfinishreason=None
        )
        with state, patch.object(asyncio, "sleep", new=AsyncMock()):
            asyncio.run(koboldcpp.KcppServerRequestHandler.handle_sse_stream(handler, params, 4))

        backend.batch_generate_abort.assert_not_called()
        events = [call.args[0] for call in handler.send_oai_sse_event.await_args_list]
        deltas = [json.loads(s)["choices"][0]["delta"] for s in events if s != "[DONE]"]
        reasoning = "".join(delta.get("reasoning_content", "") for delta in deltas)
        content = "".join(delta.get("content", "") for delta in deltas)
        return reasoning, content, params.get("sync_toolcall_potential_triggered", False)

    def test_muse_recipient_starts_in_next_chunk(self):
        end = "<|eom|><|start|>assistant"
        recipient = " to=bash<|message|><atem:function_calls>"
        self.assertEqual(self.stream(["Plan" + end, recipient], end + recipient, True), ("Plan", "", True))

    def test_muse_answer_starts_in_next_chunk(self):
        end = "<|eom|><|start|>assistant"
        recipient = " to=user<|message|>"
        self.assertEqual(
            self.stream(["Plan" + end, recipient + "Hi"], end + recipient), ("Plan", "Hi", False)
        )

    def test_gpt_oss_final_header_starts_in_previous_chunk(self):
        start = "<|start|>assistant"
        final = "<|channel|>final<|message|>"
        self.assertEqual(self.stream(["Plan" + start, final + "Hi"], start + final), ("Plan", "Hi", False))
