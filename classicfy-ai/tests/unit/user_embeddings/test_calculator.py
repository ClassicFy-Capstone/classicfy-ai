from copy import deepcopy
from datetime import datetime, timedelta
from itertools import permutations
import math
import unittest

from user_embeddings.calculator import CalculationError, calculate, normalize
from user_embeddings.schemas import CalculationRequest
from .fixtures import like, payload, profile, unit


def run(body):
    return calculate(CalculationRequest.model_validate(body)).model_dump(mode="json", by_alias=True)


class CalculatorTest(unittest.TestCase):
    def assert_vector(self, actual, coordinates):
        expected = coordinates + [0.0] * (64 - len(coordinates))
        self.assertEqual(len(actual), 64)
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(math.hypot(*actual), 1.0, places=12)

    def test_empty_snapshot_has_no_eras_and_echoes_version(self):
        result = run(payload(version=0))
        self.assertEqual(result["eraEmbeddings"], [])
        self.assertEqual(result["requestVersion"], 0)
        self.assertEqual(result["userID"], payload()["userID"])
        self.assertEqual(datetime.fromisoformat(result["computedAt"]).utcoffset(), timedelta(0))

    def test_ab_only_returns_initial_vector(self):
        result = run(payload([profile()]))["eraEmbeddings"][0]
        self.assertEqual((result["likeCount"], result["workCount"], result["abWeight"]), (0, 0, 1.0))
        self.assert_vector(result["embedding"], [1])

    def test_like_only_without_ab(self):
        result = run(payload(likes=[like()]))["eraEmbeddings"][0]
        self.assertEqual((result["likeCount"], result["workCount"], result["abWeight"]), (1, 1, 0.0))
        self.assert_vector(result["embedding"], [0, 1])

    def test_one_work_blends_ab_thirty_percent(self):
        result = run(payload([profile()], [like()]))["eraEmbeddings"][0]
        denominator = math.sqrt(0.3 ** 2 + 0.7 ** 2)
        self.assert_vector(result["embedding"], [0.3 / denominator, 0.7 / denominator])
        self.assertEqual(result["abWeight"], 0.3)

    def test_same_work_performances_have_equal_weight_regardless_of_time(self):
        result = run(payload(likes=[like("p1", vector=unit(0), time="2000-01-01T00:00:00Z"),
                                    like("p2", vector=unit(1))]))["eraEmbeddings"][0]
        self.assert_vector(result["embedding"], [1 / math.sqrt(2), 1 / math.sqrt(2)])
        self.assertEqual((result["likeCount"], result["workCount"]), (2, 1))

    def test_multiple_performances_do_not_increase_work_influence(self):
        result = run(payload(likes=[like("p1", "a", vector=unit(0)),
                                    like("p2", "a", vector=unit(0)),
                                    like("p3", "b", vector=unit(1))]))["eraEmbeddings"][0]
        denominator = math.sqrt(1 + 0.95 ** 2)
        self.assert_vector(result["embedding"], [1 / denominator, 0.95 / denominator])
        self.assertEqual((result["likeCount"], result["workCount"]), (3, 2))

    def test_each_work_mean_is_normalized_before_rank_aggregation(self):
        result = run(payload(likes=[like("p1", "a", vector=unit(0)),
                                    like("p2", "a", vector=unit(1)),
                                    like("p3", "b", vector=unit(2))]))["eraEmbeddings"][0]
        denominator = math.sqrt(1 + 0.95 ** 2)
        self.assert_vector(result["embedding"], [1 / math.sqrt(2) / denominator,
                                                1 / math.sqrt(2) / denominator, 0.95 / denominator])

    def test_two_works_ignore_ab_and_decay_newest_first(self):
        result = run(payload([profile(vector=unit(3))], [
            like("p1", "old", vector=unit(0), time="2000-01-01T00:00:00Z"),
            like("p2", "new", vector=unit(1))]))["eraEmbeddings"][0]
        denominator = math.sqrt(1 + 0.95 ** 2)
        self.assert_vector(result["embedding"], [0.95 / denominator, 1 / denominator])
        self.assertEqual(result["abWeight"], 0.0)

    def test_third_work_uses_squared_decay(self):
        result = run(payload(likes=[like("p3", "c", vector=unit(2)),
                                    like("p2", "b", vector=unit(1)),
                                    like("p1", "a", vector=unit(0))]))["eraEmbeddings"][0]
        denominator = math.sqrt(1 + 0.95 ** 2 + 0.95 ** 4)
        self.assert_vector(result["embedding"], [1 / denominator, 0.95 / denominator, 0.95 ** 2 / denominator])

    def test_tied_instants_use_composition_id_string_order(self):
        result = run(payload(likes=[like("p1", "work_2", vector=unit(1), time="2026-11-27T09:00:00+09:00"),
                                    like("p2", "work_10", vector=unit(0))]))["eraEmbeddings"][0]
        denominator = math.sqrt(1 + 0.95 ** 2)
        self.assert_vector(result["embedding"], [1 / denominator, 0.95 / denominator])

    def test_latest_remaining_like_determines_work_rank(self):
        likes = [like("old", "a", vector=unit(0), time="2020-01-01T00:00:00Z"),
                 like("new", "a", vector=unit(0), time="2026-11-28T00:00:00Z"),
                 like("other", "b", vector=unit(1))]
        before = run(payload(likes=likes))["eraEmbeddings"][0]["embedding"]
        after = run(payload(likes=[likes[0], likes[2]]))["eraEmbeddings"][0]["embedding"]
        self.assertGreater(before[0], before[1])
        self.assertLess(after[0], after[1])

    def test_remove_likes_restores_ab_weights_and_then_initial_vector(self):
        likes = [like("p1", "a"), like("p2", "b", vector=unit(2))]
        for count, weight in [(2, 0.0), (1, 0.3), (0, 1.0)]:
            with self.subTest(count=count):
                result = run(payload([profile()], likes[:count]))["eraEmbeddings"][0]
                self.assertEqual(result["abWeight"], weight)
                self.assertEqual(result["workCount"], count)
                if count == 0:
                    self.assert_vector(result["embedding"], [1])

    def test_three_eras_are_independent_and_include_union(self):
        results = run(payload([profile(), profile("romantic_impressionist", unit(2))],
                              [like(era="classical_transition"),
                               like("p2", era="romantic_impressionist", vector=unit(2))]))["eraEmbeddings"]
        self.assertEqual([r["eraGroup"] for r in results],
                         ["baroque", "classical_transition", "romantic_impressionist"])
        self.assertEqual([r["abWeight"] for r in results], [1.0, 0.0, 0.3])
        for index, result in enumerate(results):
            self.assertEqual(result["embedding"], unit(index))

    def test_input_permutations_produce_identical_vectors(self):
        likes = [like("p1", "a", vector=unit(0)), like("p2", "a", vector=unit(1)),
                 like("p3", "b", vector=unit(2))]
        expected = run(payload(likes=likes))["eraEmbeddings"]
        for order in permutations(likes):
            self.assertEqual(run(payload(likes=list(order)))["eraEmbeddings"], expected)

    def test_time_gap_does_not_change_rank_weights(self):
        likes = [like("p1", "a", time="2020-01-01T00:00:00Z"), like("p2", "b", vector=unit(2))]
        expected = run(payload(likes=likes))["eraEmbeddings"]
        likes[0]["createdAt"] = "2026-11-26T23:59:59Z"
        self.assertEqual(run(payload(likes=likes))["eraEmbeddings"], expected)

    def test_request_is_not_mutated_and_repeated_calls_do_not_accumulate(self):
        body = payload([profile()], [like()])
        request = CalculationRequest.model_validate(body)
        before = deepcopy(request.model_dump())
        first = calculate(request).era_embeddings
        self.assertEqual(calculate(request).era_embeddings, first)
        self.assertEqual(request.model_dump(), before)

    def test_cancelling_performances_fail_entire_calculation(self):
        body = payload([profile("classical_transition")],
                       [like("p1", vector=unit(0)), like("p2", vector=unit(0, -1))])
        with self.assertRaises(CalculationError):
            run(body)

    def test_near_zero_mean_is_rejected_and_mean_threshold_is_not_sum_threshold(self):
        vector = [-math.sqrt(1 - (1.5e-12) ** 2), 1.5e-12] + [0.0] * 62
        with self.assertRaises(CalculationError):
            run(payload(likes=[like("p1", vector=unit(0)), like("p2", vector=vector)]))

    def test_rank_weighted_work_vectors_can_cancel_and_must_fail(self):
        # Form a triangle with side lengths 1, .95 and .95²: each individual
        # work is valid but their weighted mean is zero.
        second_weight, third_weight = 0.95, 0.95 ** 2
        cosine = (third_weight ** 2 - 1 - second_weight ** 2) / (2 * second_weight)
        sine = math.sqrt(1 - cosine ** 2)
        second = [cosine, sine] + [0.0] * 62
        third = [-(1 + second_weight * cosine) / third_weight,
                 -second_weight * sine / third_weight] + [0.0] * 62
        with self.assertRaises(CalculationError):
            run(payload(likes=[like("p1", "a", vector=unit(0)),
                               like("p2", "b", vector=second), like("p3", "c", vector=third)]))

    def test_normalization_threshold_is_inclusive(self):
        for magnitude in [0, 1e-13, 1e-12]:
            with self.subTest(magnitude=magnitude), self.assertRaises(CalculationError):
                normalize(unit(0, magnitude))
        self.assertEqual(normalize(unit(0, 1.01e-12)), unit())


if __name__ == "__main__":
    unittest.main()
