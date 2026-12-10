from copy import deepcopy
import math
import unittest

from pydantic import ValidationError

from user_embeddings.schemas import CalculationRequest
from .fixtures import like, payload, profile, unit


class SchemaTest(unittest.TestCase):
    def test_valid_snapshot_keeps_identity_and_normalizes_permitted_roundoff(self):
        body = payload([profile(vector=unit(0, 1.0005))], [like(vector=unit(1, 0.9995))])
        before = deepcopy(body)
        result = CalculationRequest.model_validate(body)
        self.assertEqual(result.user_id, body["userID"])
        self.assertEqual(result.request_version, 7)
        self.assertEqual(result.ab_profiles[0].embedding, unit())
        self.assertEqual(result.likes[0].performance_embedding, unit(1))
        self.assertEqual(body, before)

    def test_missing_required_top_level_fields(self):
        for field in payload():
            with self.subTest(field=field), self.assertRaises(ValidationError):
                body = payload()
                del body[field]
                CalculationRequest.model_validate(body)

    def test_missing_nested_fields(self):
        for item, key in [(profile(), "abProfiles"), (like(), "likes")]:
            for field in item:
                with self.subTest(key=key, field=field), self.assertRaises(ValidationError):
                    entry = deepcopy(item)
                    del entry[field]
                    body = payload()
                    body[key] = [entry]
                    CalculationRequest.model_validate(body)

    def test_version_requires_nonnegative_integer_without_coercion(self):
        for version in [-1, True, False, 1.0, "1", None]:
            with self.subTest(version=version), self.assertRaises(ValidationError):
                CalculationRequest.model_validate(payload(version=version))
        self.assertEqual(CalculationRequest.model_validate(payload(version=0)).request_version, 0)

    def test_uuid_requires_uuid_string(self):
        for value in [None, 1, True, "not-a-uuid", ""]:
            with self.subTest(value=value), self.assertRaises(ValidationError):
                CalculationRequest.model_validate({**payload(), "userID": value})

    def test_vector_dimension_and_container(self):
        for value in [[], [0.0] * 63, [0.0] * 65, "vector", None, tuple(unit())]:
            with self.subTest(value=str(value)[:30]), self.assertRaises(ValidationError):
                CalculationRequest.model_validate(payload([profile(vector=value)] if value is not None
                                                         else [{"eraGroup": "baroque", "embedding": None}]))

    def test_vector_numbers_are_strict_and_finite_in_both_input_types(self):
        for value in [True, False, "0", None, math.nan, math.inf, -math.inf, 10 ** 1000]:
            for key in ["abProfiles", "likes"]:
                with self.subTest(value=str(value)[:20], key=key), self.assertRaises(ValidationError):
                    vector = unit()
                    vector[1] = value
                    body = payload()
                    body[key] = [profile(vector=vector) if key == "abProfiles" else like(vector=vector)]
                    CalculationRequest.model_validate(body)

    def test_zero_and_unnormalized_vectors_are_rejected(self):
        for value in [[0.0] * 64, unit(0, 1.002), unit(0, 0.998), [1e308] * 64]:
            with self.subTest(value=value[0]), self.assertRaises(ValidationError):
                CalculationRequest.model_validate(payload(likes=[like(vector=value)]))

    def test_created_at_requires_timezone_and_string(self):
        for time in ["2026-11-27", "2026-11-27T00:00:00", "invalid", 1795737600, True, None,
                     "0001-01-01T00:00:00+09:00"]:
            with self.subTest(time=time), self.assertRaises(ValidationError):
                CalculationRequest.model_validate(payload(likes=[like(time=time)]))

    def test_created_at_offsets_are_compared_as_instants(self):
        request = CalculationRequest.model_validate(payload(likes=[
            like("p1", time="2026-11-27T09:00:00+09:00"),
            like("p2", time="2026-11-27T00:00:00Z")]))
        self.assertEqual(request.likes[0].created_at, request.likes[1].created_at)

    def test_duplicate_performance_is_rejected_even_across_eras(self):
        with self.assertRaises(ValidationError):
            CalculationRequest.model_validate(payload(likes=[like(), like(era="romantic_impressionist")]))

    def test_duplicate_ab_era_is_rejected(self):
        with self.assertRaises(ValidationError):
            CalculationRequest.model_validate(payload([profile(), profile()]))

    def test_unknown_era_is_rejected(self):
        for body in [payload([profile("romantic")]), payload(likes=[like(era="classical")])]:
            with self.subTest(body=body), self.assertRaises(ValidationError):
                CalculationRequest.model_validate(body)

    def test_empty_or_nonstring_catalog_ids_are_rejected(self):
        for key in ["performanceID", "compositionID"]:
            for value in ["", 12, None, True]:
                with self.subTest(key=key, value=value), self.assertRaises(ValidationError):
                    item = like()
                    item[key] = value
                    CalculationRequest.model_validate(payload(likes=[item]))

    def test_unknown_fields_and_snake_case_wire_names_are_rejected(self):
        for body in [{**payload(), "user_id": "unexpected"},
                     {**payload(), "iscoldstart": 0},
                     payload(likes=[{**like(), "extra": 1}])]:
            with self.assertRaises(ValidationError):
                CalculationRequest.model_validate(body)

    def test_empty_arrays_and_like_only_eras_are_valid(self):
        CalculationRequest.model_validate(payload())
        CalculationRequest.model_validate(payload(likes=[like()]))


if __name__ == "__main__":
    unittest.main()
