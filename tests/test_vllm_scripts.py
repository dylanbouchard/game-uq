"""CPU-only checks for launch configuration and API smoke-check contract."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VllmScriptsTest(unittest.TestCase):
    def test_dry_run_needs_no_vllm_and_keeps_credentials_out_of_command(self):
        runner = load_script("run_vllm")
        output = io.StringIO()
        with patch("sys.argv", ["run_vllm", "--model", "Qwen/Qwen3-8B", "--dry-run"]), \
                patch.dict("os.environ", {"VLLM_API_KEY": "secret"}), \
                contextlib.redirect_stdout(output):
            runner.main()
        command = output.getvalue()
        self.assertIn("--max-logprobs 50", command)
        self.assertIn("--generation-config vllm", command)
        self.assertIn('"enable_thinking": false', command)
        self.assertNotIn("secret", command)

    def test_external_bind_requires_key(self):
        runner = load_script("run_vllm")
        with patch("sys.argv", ["run_vllm", "--model", "x", "--host", "0.0.0.0", "--dry-run"]), \
                patch.dict("os.environ", {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                runner.main()
        self.assertEqual(error.exception.code, 2)

    def test_smoke_checks_logprobs_and_auth(self):
        checker = load_script("check_vllm")
        for alternatives, passes in [(2, True), (0, False)]:
            responses = [{"data": [{"id": "local"}]}, {"choices": [{
                "message": {"content": "ANSWER: 4"}, "finish_reason": "stop",
                "logprobs": {"content": [{"logprob": -0.1,
                                           "top_logprobs": [{}] * alternatives}]}}]}]
            requests = []

            def urlopen(req, timeout):
                requests.append(req)
                return io.BytesIO(json.dumps(responses.pop(0)).encode())

            with patch("sys.argv", ["check_vllm", "--top-logprobs", "2"]), \
                    patch.dict("os.environ", {"VLLM_API_KEY": "test-key"}), \
                    patch("urllib.request.urlopen", side_effect=urlopen), \
                    contextlib.redirect_stdout(io.StringIO()):
                if passes:
                    checker.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, "Missing requested"):
                        checker.main()
            payload = json.loads(requests[1].data)
            self.assertEqual(payload["model"], "local")
            self.assertEqual(payload["top_logprobs"], 2)
            self.assertEqual(requests[1].get_header("Authorization"), "Bearer test-key")


if __name__ == "__main__":
    unittest.main()
