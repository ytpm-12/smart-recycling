import unittest
from src.classifier import WasteClassifier

class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.c = WasteClassifier({"plastic bottle":"Recyclable","battery":"Hazardous"}, .5)

    def test_known(self):
        self.assertEqual(self.c.classify("Plastic_Bottle", .9).category, "Recyclable")
    def test_hazardous(self):
        self.assertEqual(self.c.classify("battery", .8).category, "Hazardous")
    def test_low_confidence(self):
        self.assertEqual(self.c.classify("battery", .49).category, "Uncertain")
    def test_boundary(self):
        self.assertEqual(self.c.classify("battery", .5).category, "Hazardous")
    def test_unmapped(self):
        self.assertEqual(self.c.classify("unknown", .99).category, "Uncertain")
    def test_invalid_score(self):
        self.assertEqual(self.c.classify("battery", float("nan")).category, "Uncertain")
    def test_invalid_rule(self):
        with self.assertRaises(ValueError):
            WasteClassifier({"x":"invalid"})
