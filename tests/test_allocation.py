import unittest
from src.allocation import allocate_ranks, adjusted_scores

class AllocationTests(unittest.TestCase):
    def test_constant_scores(self):
        assert adjusted_scores([[2, 4], [2, 4]], beta=1) == [2, 4]

    def test_penalize_variable_score(self):
        s = adjusted_scores([[3, 1], [1, 1]], beta=1)
        assert s[0] < 2
        assert s[1] == 1

    def test_exact_budget(self):
        scores=[1,4,2,3,1,6]
        costs=[10,10,10,20,20,20]
        ranks=allocate_ranks(scores,costs)
        assert sum(r*c for r,c in zip(ranks,costs)) == 4*sum(costs)
        assert all(2 <= r <= 8 for r in ranks)

    def test_heterogeneous_singletons(self):
        assert allocate_ranks([3, 2, 5], [10, 20, 30]) == [4,4,4]

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            allocate_ranks([1, float('nan')], [1,1])
        with self.assertRaises(ValueError):
            adjusted_scores([[1,2]], beta=1)

if __name__ == "__main__":
    unittest.main()
