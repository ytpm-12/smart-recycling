from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.audit_dataset import audit

class AuditTests(unittest.TestCase):
    def test_valid_and_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train","val","test"):
                im = root/"images"/split/"a.jpg"
                lab = root/"labels"/split/"a.txt"
                im.parent.mkdir(parents=True)
                lab.parent.mkdir(parents=True)
                im.write_bytes(split.encode())
                lab.write_text("0 0.5 0.5 0.2 0.2")
            self.assertFalse(audit(root,{0:"bottle"})["issues"])
            (root/"images/test/a.jpg").write_bytes(b"train")
            self.assertTrue(any("duplicate" in i for i in audit(root,{0:"bottle"})["issues"]))
    def test_invalid_bbox(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"images/train").mkdir(parents=True)
            (root/"labels/train").mkdir(parents=True)
            (root/"images/train/a.png").write_bytes(b"dummy")
            (root/"labels/train/a.txt").write_text("0 0.5 0.5 -1 0.2")
            self.assertTrue(any("bounding box" in i for i in audit(root,{0:"bottle"})["issues"]))
