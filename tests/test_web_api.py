"""API validation without loading YOLO or executing GPU inference."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_WEB_TESTS = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx"))

@unittest.skipUnless(HAS_WEB_TESTS, "Install FastAPI and httpx to run API tests")
class WebApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        import web_app
        self.web = web_app
        self.client = TestClient(web_app.app)
        self.headers = {"content-type": "application/octet-stream"}

    def test_static_interface(self):
        for path in ("/", "/assets/style.css", "/assets/app.js"):
            self.assertEqual(self.client.get(path).status_code, 200)

    def test_unknown_model(self):
        with patch.object(self.web, "available_models", return_value={}):
            self.assertEqual(self.client.get("/api/models").json(), {"models": []})
            self.assertEqual(self.client.post("/api/analyze?model=unknown", content=b"invalid", headers=self.headers).status_code, 400)

    def test_content_and_size_validation(self):
        self.assertEqual(self.client.post("/api/analyze?model=x", content=b"invalid").status_code, 415)
        with patch.object(self.web, "MAX_BYTES", 4):
            self.assertEqual(self.client.post("/api/analyze?model=x", content=b"12345", headers=self.headers).status_code, 413)

    def test_mocked_inference_and_parameter_validation(self):
        with patch.object(self.web, "available_models", return_value={"YOLOv8n": Path("example.pt")}), \
             patch.object(self.web, "analyze", return_value={"rows": [], "counts": {}}) as mock:
            response = self.client.post("/api/analyze?model=YOLOv8n", content=b"image", headers=self.headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["rows"], [])
            mock.assert_called_once_with(b"image", "YOLOv8n", "cpu", .5)
            for suffix in ("&device=unknown", "&threshold=2"):
                self.assertEqual(self.client.post("/api/analyze?model=YOLOv8n"+suffix, content=b"image", headers=self.headers).status_code, 422)

if __name__ == "__main__":
    unittest.main()
