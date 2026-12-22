import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from context_management_jobs import ContextManagementJobs, JobError
from context_management_koboldcpp import make_native_compaction_generator


class ContextArtifactLimitTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.manager = ContextManagementJobs(Path(self.temp_dir.name) / "maintenance.sqlite3")

    def _save(self, namespace, key, payload):
        return self.manager.save_artifact(
            namespace,
            key,
            "map",
            hashlib.sha256((namespace + key).encode("utf-8")).hexdigest(),
            payload,
        )

    def test_artifact_statistics_count_utf8_bytes(self):
        artifact = {"text": "café"}
        self._save("unicode", "map:00001", artifact)
        expected = len(
            json.dumps(artifact, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        self.assertEqual(self.manager.artifact_stats("unicode")["bytes"], expected)

    def test_namespace_quota_rejects_new_artifact_without_deleting_recovery_data(self):
        limit = 8 * 1024 * 1024
        with patch.dict(os.environ, {"KOBOLDCPP_CONTEXT_ARTIFACT_MAX_NAMESPACE_BYTES": str(limit)}):
            first = {"payload": "a" * (5 * 1024 * 1024)}
            second = {"payload": "b" * (4 * 1024 * 1024)}
            self._save("bounded", "map:00001", first)
            with self.assertRaises(JobError) as raised:
                self._save("bounded", "map:00002", second)
        self.assertEqual(raised.exception.code, "artifact_namespace_quota_exceeded")
        stats = self.manager.artifact_stats("bounded")
        self.assertEqual(stats["total"], 1)
        self.assertGreater(stats["bytes"], 5 * 1024 * 1024)

    def test_global_quota_rejects_new_namespace_without_deleting_recovery_data(self):
        limit = 8 * 1024 * 1024
        with patch.dict(os.environ, {"KOBOLDCPP_CONTEXT_ARTIFACT_MAX_TOTAL_BYTES": str(limit)}):
            first = {"payload": "a" * (5 * 1024 * 1024)}
            second = {"payload": "b" * (4 * 1024 * 1024)}
            self._save("global-a", "map:00001", first)
            with self.assertRaises(JobError) as raised:
                self._save("global-b", "map:00001", second)
        self.assertEqual(raised.exception.code, "artifact_store_quota_exceeded")
        self.assertEqual(self.manager.artifact_stats("global-a")["total"], 1)
        self.assertEqual(self.manager.artifact_stats("global-b")["total"], 0)

    def test_oversized_single_artifact_is_rejected(self):
        artifact = {"payload": "x" * (8 * 1024 * 1024)}
        with self.assertRaises(JobError) as raised:
            self._save("single", "map:00001", artifact)
        self.assertEqual(raised.exception.code, "artifact_too_large")

    def test_acknowledgement_runs_non_destructive_artifact_lifecycle(self):
        def runner(cancel_event, report):
            return {"compacted_state": {"messages": ["preserved"]}}

        accepted = self.manager.submit("session-1", "ticket-1", runner)
        self.manager.wait_for_idle(timeout=5)
        completed = self.manager.get(accepted["operation_id"], "session-1")
        self.assertEqual(completed["status"], "succeeded")
        acknowledged = self.manager.acknowledge(
            accepted["operation_id"], "session-1", completed["checkpoint_sha256"]
        )
        self.assertEqual(acknowledged["status"], "acknowledged")


class TransientVulkanRetryTests(unittest.TestCase):
    def test_command_buffer_begin_exception_retries_same_native_generation(self):
        calls = []

        def native_generate(request, stream_flag=False):
            calls.append(request)
            if len(calls) < 3:
                raise RuntimeError("Generation encountered an exception: vk::CommandBuffer::begin")
            return {
                "status": 1,
                "text": '{"summary":"recovered"}',
                "stopreason": 1,
                "completion_tokens": 8,
                "prompt_tokens": 12,
            }

        generate = make_native_compaction_generator(native_generate, context_limit=8192)
        with patch("context_management_koboldcpp.time.sleep") as sleep:
            result = generate("Return only this compact JSON object", 128)

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[1], calls[2])
        self.assertEqual([item.args[0] for item in sleep.call_args_list], [0.5, 1.0])
        self.assertEqual(result["native_retry_count"], 2)
        self.assertEqual(result["native_retry_wait_seconds"], 1.5)
        self.assertEqual(result["status"], 1)

    def test_unrelated_native_exception_is_not_retried(self):
        calls = []

        def native_generate(request, stream_flag=False):
            calls.append(request)
            raise RuntimeError("GPU allocation failed")

        generate = make_native_compaction_generator(native_generate, context_limit=8192)
        with patch("context_management_koboldcpp.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "GPU allocation failed"):
                generate("Return only this compact JSON object", 128)

        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

    def test_generic_native_error_stop_reason_is_not_blindly_retried(self):
        calls = []

        def native_generate(request, stream_flag=False):
            calls.append(request)
            return {"status": -1, "text": "", "stopreason": -2}

        generate = make_native_compaction_generator(native_generate, context_limit=8192)
        with patch("context_management_koboldcpp.time.sleep") as sleep:
            result = generate("Return only this compact JSON object", 128)

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["native_retry_count"], 0)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
