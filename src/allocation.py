"""Cost-preserving, stability-adjusted LoRA rank allocation.

This is an experimental heuristic, not a globally optimal solver. Cost-preserving
exchanges occur only among modules with the same parameter cost.
"""
from __future__ import annotations
import math
from typing import Sequence

def adjusted_scores(samples: Sequence[Sequence[float]], beta: float = 1.0) -> list[float]:
    """Return max(0, mean - beta * sample_std) per module.

    samples is shaped [calibration_subset, module]. Score normalization should
    be performed consistently by the calling experiment.
    """
    if not samples or len(samples) < 2:
        raise ValueError("At least two calibration subsets are required")
    width = len(samples[0])
    if width == 0 or any(len(row) != width for row in samples):
        raise ValueError("Scores must be a nonempty rectangular matrix")
    if beta < 0 or not math.isfinite(beta):
        raise ValueError("Invalid beta")
    out = []
    for column in zip(*samples):
        values = [float(v) for v in column]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Scores must be finite and nonnegative")
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v-mean)**2 for v in values) / (len(values)-1))
        out.append(max(0.0, mean-beta*sd))
    return out

def allocate_ranks(scores: Sequence[float], costs: Sequence[int], *,
                   baseline: int = 4, minimum: int = 2, maximum: int = 8) -> list[int]:
    """Greedily maximize sum(score_i * log(1+rank_i)) at exact baseline budget.

    Exchanges are restricted to equal-cost module groups to preserve budget.
    """
    scores, costs = list(scores), list(costs)
    if not scores or len(scores) != len(costs):
        raise ValueError("scores and costs must have equal positive length")
    if not (0 < minimum <= baseline <= maximum):
        raise ValueError("Invalid rank limits")
    if any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError("Scores must be nonnegative and finite")
    if any(not isinstance(c, int) or c <= 0 for c in costs):
        raise ValueError("Costs must be positive integers")
    ranks = [baseline] * len(scores)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(costs):
        groups.setdefault(c, []).append(i)
    for ids in groups.values():
        while True:
            best_gain = 1e-12
            best_pair = None
            for i in ids:
                if ranks[i] >= maximum:
                    continue
                gain_in = scores[i] * math.log((ranks[i]+2)/(ranks[i]+1))
                for j in ids:
                    if i == j or ranks[j] <= minimum:
                        continue
                    gain_out = scores[j] * math.log(ranks[j]/(ranks[j]+1))
                    gain = gain_in + gain_out
                    if gain > best_gain:
                        best_gain, best_pair = gain, (i, j)
            if best_pair is None:
                break
            i, j = best_pair
            ranks[i] += 1
            ranks[j] -= 1
    assert sum(r*c for r,c in zip(ranks,costs)) == baseline*sum(costs)
    return ranks
