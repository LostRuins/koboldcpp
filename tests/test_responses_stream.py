import json
import os
import unittest
from urllib.request import Request, urlopen


@unittest.skipUnless(os.environ.get("KOBOLDCPP_TEST_URL"), "requires a running KoboldCpp text model")
class ResponsesStreamTests(unittest.TestCase):
    def test_final_tokens_arrive_as_responses_deltas(self):
        request = Request(
            f"{os.environ['KOBOLDCPP_TEST_URL']}/v1/responses",
            data=json.dumps({
                "input": "Write a long list of fruits, one by one.",
                "temperature": 0,
                "max_output_tokens": 1,
                "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            events = [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]

        done = next(event["text"] for event in events if event.get("type") == "response.output_text.done")
        deltas = "".join(event["delta"] for event in events if event.get("type") == "response.output_text.delta")
        self.assertTrue(done)
        self.assertEqual(deltas, done)
        self.assertEqual(events[0].get("type"), "response.created")
        self.assertEqual(events[-1].get("type"), "response.completed")
