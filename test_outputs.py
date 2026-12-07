import json
import re
import unittest
from pathlib import Path

class ReleaseOutputs(unittest.TestCase):
    def test_provenance(self):
        report = json.loads(Path("docs/results.json").read_text())
        self.assertTrue(report["provenance"])
        for source in report["provenance"].values():
            self.assertTrue(source["url"].startswith("https://"))
            self.assertTrue(re.fullmatch("[a-f0-9]{64}", source["sha256"]))
            self.assertGreater(source["bytes"], 0)

    def test_interface_links_results(self):
        self.assertIn('href="results.json"', Path("docs/index.html").read_text())
