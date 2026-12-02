from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from user_embeddings.api import app
from .fixtures import like, payload, profile, unit

PATH = "/user-embeddings/calculate"


class APITest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def test_success_uses_backend_wire_fields_without_wrapper(self):
        response = self.client.post(PATH, json=payload([profile()], [like()]))
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"userID", "requestVersion", "computedAt", "eraEmbeddings"})
        self.assertEqual(set(body["eraEmbeddings"][0]),
                         {"eraGroup", "embedding", "likeCount", "workCount", "abWeight"})
        self.assertEqual(body["eraEmbeddings"][0]["abWeight"], 0.3)
        self.assertEqual(body["userID"], payload()["userID"])
        self.assertEqual(body["requestVersion"], 7)

    def test_likes_without_ab_and_empty_snapshot(self):
        response = self.client.post(PATH, json=payload(likes=[like()]))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["eraEmbeddings"][0]["abWeight"], 0.0)
        response = self.client.post(PATH, json=payload())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["eraEmbeddings"], [])

    def test_malformed_json_and_nonobject_body_are_422(self):
        for body in ["{", "[]", "null", '"string"']:
            with self.subTest(body=body):
                self.assertEqual(self.client.post(PATH, content=body,
                                 headers={"Content-Type": "application/json"}).status_code, 422)

    def test_wrong_types_do_not_coerce_and_errors_do_not_echo_inputs(self):
        for version in [True, "1", 1.0]:
            response = self.client.post(PATH, json=payload(likes=[like()], version=version))
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json(), {"detail": "invalid calculation request"})

    def test_nonfinite_json_constants_are_422_not_serialization_500(self):
        for value in [float("nan"), float("inf"), float("-inf")]:
            vector = unit()
            vector[1] = value
            response = self.client.post(PATH, content=json.dumps(payload(likes=[like(vector=vector)])),
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(response.json(), {"detail": "invalid calculation request"})

    def test_one_failed_era_returns_no_partial_success(self):
        body = payload([profile("baroque")], [
            like("p1", era="romantic_impressionist", vector=unit(0)),
            like("p2", era="romantic_impressionist", vector=unit(0, -1))])
        response = self.client.post(PATH, json=body)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("eraEmbeddings", response.json())

    def test_unexpected_error_is_safe_json_500(self):
        with patch("user_embeddings.api.calculate", side_effect=RuntimeError("private-input")):
            response = self.client.post(PATH, json=payload())
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "internal calculation error"})

    def test_concurrent_users_and_versions_do_not_share_state(self):
        def call(index):
            body = payload(likes=[like(vector=unit(index))], version=index)
            body["userID"] = f"550e8400-e29b-41d4-a716-{index:012d}"
            with TestClient(app) as client:
                response = client.post(PATH, json=body)
            return body, response

        with ThreadPoolExecutor(max_workers=4) as executor:
            for body, response in executor.map(call, range(8)):
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["userID"], body["userID"])
                self.assertEqual(result["requestVersion"], body["requestVersion"])
                self.assertEqual(result["eraEmbeddings"][0]["embedding"], unit(body["requestVersion"]))

    def test_openapi_documents_wire_schema_and_errors(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        schema = response.json()
        operation = schema["paths"][PATH]["post"]
        self.assertTrue({"200", "422", "500"}.issubset(operation["responses"]))
        request = schema["components"]["schemas"]["CalculationRequest"]
        self.assertEqual(set(request["required"]), {"userID", "requestVersion", "abProfiles", "likes"})
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
