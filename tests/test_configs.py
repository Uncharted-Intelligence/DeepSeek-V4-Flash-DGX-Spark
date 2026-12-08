import re
import unittest

from helpers import ROOT, read_env

TP1 = ROOT / "configs/tp1.env.example"
TP2 = ROOT / "configs/tp2.env.example"
REQUIRED = {
    "IMAGE",
    "MODEL_DIR",
    "CACHE_DIR",
    "DSV4_HOST",
    "DSV4_PORT",
    "SERVED_MODEL_NAME",
    "MAX_MODEL_LEN",
    "MAX_NUM_SEQS",
    "DSV4_FP6",
    "TP_SIZE",
    "TP_RANK",
    "NNODES",
}
PLACEHOLDER = re.compile(r"^<[a-z0-9-]+>$")
TP2_ONLY = {"RENDEZVOUS", "DSV4_ROCE_HCAS", "DSV4_ROCE_GID_INDEX"}


class ConfigTest(unittest.TestCase):
    def test_keys_unique_and_required_present(self):
        for path in (TP1, TP2):
            keys = [k for k, _ in read_env(path)]
            self.assertEqual(len(keys), len(set(keys)), path.name)
            self.assertLessEqual(REQUIRED, set(keys), path.name)

    def test_values_are_plain_or_whole_placeholders(self):
        for path in (TP1, TP2):
            for key, value in read_env(path):
                self.assertRegex(key, r"^[A-Z][A-Z0-9_]*$")
                self.assertTrue(value, f"{path.name}: {key} is empty")
                if "<" in value or ">" in value:
                    self.assertRegex(value, PLACEHOLDER, f"{path.name}: {key}")
                self.assertNotRegex(value, r"[\s\"'$`]", f"{path.name}: {key}")

    def test_tp2_matches_tp1_except_parallel_settings(self):
        tp1, tp2 = dict(read_env(TP1)), dict(read_env(TP2))
        self.assertLessEqual(set(tp1), set(tp2))
        differ = {k for k in tp1 if tp1[k] != tp2[k]}
        self.assertEqual(differ, {"MAX_MODEL_LEN", "TP_SIZE", "TP_RANK", "NNODES"})
        extra = set(tp2) - set(tp1)
        self.assertEqual(extra, TP2_ONLY)

    def test_stock_serving_values(self):
        tp1 = dict(read_env(TP1))
        tp2 = dict(read_env(TP2))
        self.assertEqual(tp1["DSV4_HOST"], "127.0.0.1")
        self.assertEqual(tp1["DSV4_PORT"], "8000")
        self.assertEqual(tp1["SERVED_MODEL_NAME"], "deepseek-v4-flash")
        self.assertEqual(tp1["DSV4_FP6"], "on")
        self.assertEqual(tp1["MAX_MODEL_LEN"], "32768")
        self.assertEqual(tp1["TP_SIZE"], "1")
        self.assertEqual(tp1["TP_RANK"], "0")
        self.assertEqual(tp1["NNODES"], "1")
        self.assertEqual(tp2["MAX_MODEL_LEN"], "262144")
        self.assertEqual(tp2["TP_SIZE"], "2")
        self.assertEqual(tp2["NNODES"], "2")


class LockTest(unittest.TestCase):
    def test_pins(self):
        lock = dict(read_env(ROOT / "upstream.lock"))
        self.assertEqual(
            set(lock),
            {"CUDA_DEVEL_IMAGE", "CUDA_RUNTIME_IMAGE", "MODEL_REPO", "MODEL_REVISION"},
        )
        for key in ("CUDA_DEVEL_IMAGE", "CUDA_RUNTIME_IMAGE"):
            self.assertRegex(lock[key], r"@sha256:[0-9a-f]{64}$")
        self.assertRegex(lock["MODEL_REPO"], r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
        self.assertRegex(lock["MODEL_REVISION"], r"^[0-9a-f]{40}$")

    def test_model_checksums(self):
        lines = (ROOT / "model.sha256").read_text().splitlines()
        for line in lines:
            self.assertRegex(line, r"^[0-9a-f]{64}  (fp6/)?[\w.-]+$")
        paths = [line.split("  ", 1)[1] for line in lines]
        expected = {
            "fp6/wfmt-e2m3rel32.safetensors",
            "fp6/wfmt.json",
            "model.safetensors.index.json",
            "quantize_config.json",
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            *(f"model-{i:05d}-of-00010.safetensors" for i in range(1, 11)),
        }
        self.assertEqual(sorted(paths), sorted(expected))


if __name__ == "__main__":
    unittest.main()
