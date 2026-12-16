import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import koboldcpp

URL = "https://huggingface.co/org/repo/resolve/main/model-q4.gguf"


def fake_run_factory(payload, fail):
    # stands in for curl: writes the -o target, then fails when the connection drops mid-transfer
    def fake_run(cmd, **kwargs):
        target = cmd[cmd.index("-fLo") + 1]
        with open(target, "wb") as f:
            f.write(payload)
        if fail:
            raise subprocess.CalledProcessError(18, cmd)
        return subprocess.CompletedProcess(cmd, 0)
    return fake_run


class DownloaderTest(unittest.TestCase):
    def run_download(self, tmp, payload, fail):
        koboldcpp.args = Namespace(downloaddir=tmp, nocertify=False)
        with mock.patch.object(koboldcpp, "get_kcpp_bin_path", return_value=os.path.join(tmp, "missing")), \
                mock.patch.object(koboldcpp, "resolve_huggingface_xet_url", side_effect=lambda u: u), \
                mock.patch("shutil.which", side_effect=lambda n: "curl" if n == "curl" else None), \
                mock.patch("subprocess.run", side_effect=fake_run_factory(payload, fail)):
            return koboldcpp.downloader_internal(URL, "auto", True)

    def test_interrupted_curl_download_is_not_reused_as_complete(self):
        # curl dies mid-transfer (exit 18): the truncated file must not be picked up as an existing model on the next launch
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.run_download(tmp, b"x" * 1000, fail=True))
            self.assertFalse(os.path.exists(os.path.join(tmp, "model-q4.gguf")))

    def test_finished_curl_download_lands_at_final_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_download(tmp, b"x" * 1000, fail=False)
            self.assertEqual(os.path.basename(out), "model-q4.gguf")
            self.assertEqual(os.path.getsize(out), 1000)
            self.assertFalse(os.path.exists(out + ".part"))


if __name__ == "__main__":
    unittest.main()
