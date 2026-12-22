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

    def test_zero_and_negative_artifact_limits_disable_each_ceiling(self):
        artifact = {"payload": "x" * (8 * 1024 * 1024 + 1)}
        settings = {
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_BYTES": "0",
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_NAMESPACE_BYTES": "-1",
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_TOTAL_BYTES": "0",
        }
        with patch.dict(os.environ, settings):
            saved = self._save("unlimited", "map:00001", artifact)
        self.assertTrue(saved["artifact_sha256"])
        self.assertEqual(self.manager.artifact_stats("unlimited")["total"], 1)

    def test_storage_limit_parser_preserves_arbitrary_positive_and_disabled_values(self):
        with patch.dict(os.environ, {"TEST_LIMIT": "10995116277760"}):
            self.assertEqual(self.manager._configured_storage_limit("TEST_LIMIT", 7), 10995116277760)
        with patch.dict(os.environ, {"TEST_LIMIT": "0"}):
            self.assertEqual(self.manager._configured_storage_limit("TEST_LIMIT", 7), 0)
        with patch.dict(os.environ, {"TEST_LIMIT": "-4096"}):
            self.assertEqual(self.manager._configured_storage_limit("TEST_LIMIT", 7), -4096)

    def test_artifact_search_zero_or_negative_limit_returns_all_matches(self):
        self._save("search", "map:00001", {"n": 1})
        self._save("search", "map:00002", {"n": 2})
        unlimited = self.manager.list_artifacts(namespace="search", limit=0)
        negative = self.manager.list_artifacts(namespace="search", limit=-1)
        limited = self.manager.list_artifacts(namespace="search", limit=1)
        self.assertEqual(len(unlimited["items"]), 2)
        self.assertTrue(unlimited["unlimited"])
        self.assertEqual(len(negative["items"]), 2)
        self.assertTrue(negative["unlimited"])
        self.assertEqual(len(limited["items"]), 1)
        self.assertFalse(limited["unlimited"])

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

    def test_zero_or_negative_retry_limit_means_unlimited_retries(self):
        for configured_limit in ("0", "-1"):
            with self.subTest(configured_limit=configured_limit):
                calls = []

                def native_generate(request, stream_flag=False):
                    calls.append(request)
                    if len(calls) < 6:
                        raise RuntimeError("Generation encountered an exception: vk::CommandBuffer::begin")
                    return {"status": 1, "text": '{"summary":"recovered"}', "stopreason": 1}

                generate = make_native_compaction_generator(native_generate, context_limit=8192)
                with patch.dict(os.environ, {"KOBOLDCPP_CONTEXT_VULKAN_RETRY_MAX_ATTEMPTS": configured_limit}):
                    with patch("context_management_koboldcpp.time.sleep") as sleep:
                        result = generate("Return only this compact JSON object", 128)
                self.assertEqual(len(calls), 6)
                self.assertEqual(result["native_retry_count"], 5)
                self.assertEqual(sleep.call_count, 5)

    def test_positive_retry_limit_is_honored_without_a_three_attempt_cap(self):
        calls = []

        def native_generate(request, stream_flag=False):
            calls.append(request)
            if len(calls) < 5:
                raise RuntimeError("Generation encountered an exception: vk::CommandBuffer::begin")
            return {"status": 1, "text": '{"summary":"recovered"}', "stopreason": 1}

        generate = make_native_compaction_generator(native_generate, context_limit=8192)
        with patch.dict(os.environ, {"KOBOLDCPP_CONTEXT_VULKAN_RETRY_MAX_ATTEMPTS": "4"}):
            with patch("context_management_koboldcpp.time.sleep") as sleep:
                result = generate("Return only this compact JSON object", 128)
        self.assertEqual(len(calls), 5)
        self.assertEqual(result["native_retry_count"], 4)
        self.assertEqual(sleep.call_count, 4)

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
