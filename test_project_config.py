import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

class ConfigTests(unittest.TestCase):
    def probe(self, *args):
        env = dict(os.environ)
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("HF_DATASETS_OFFLINE", None)
        code = "import project_config as c,json; print(json.dumps([str(c.ROOT),c.OFFLINE,str(c.ALPACA_PATH),str(c.checkpoint_path('outputs/calibration-shrinkage/results/x.pt'))]))"
        out = subprocess.check_output([sys.executable, "-c", code, *args], cwd=Path(__file__).parent, env=env, text=True)
        return json.loads(out)
    def test_default_root_and_online(self):
        r = self.probe()
        self.assertEqual(Path(r[0]), Path(__file__).resolve().parent)
        self.assertFalse(r[1])
        self.assertEqual(Path(r[2]), Path(r[0]) / "data/alpaca/data.json")
        self.assertEqual(Path(r[3]), Path(r[0]) / "results/x.pt")
    def test_offline_and_data_override(self):
        r = self.probe("--offline", "--data-dir", "custom-input")
        self.assertTrue(r[1])
        self.assertEqual(Path(r[2]), Path(r[0]) / "custom-input/alpaca/data.json")
    def test_conflicting_modes_rejected(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.probe("--offline", "--online")

if __name__ == "__main__":
    unittest.main()
