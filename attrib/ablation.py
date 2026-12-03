"""Modality ablation: how much does the score fall when one modality is removed?"""

from attrib.value import ValueFn

FULL = frozenset({1, 2})


def ablation(value: ValueFn) -> dict[str, float]:
    """Drop in value from removing each modality, plus the values behind it.

    ``drop_1`` = v({1,2}) - v({2}): what is lost when modality 1 is replaced
    by the baseline. ``drop_2`` is the same for modality 2. Drops do not add up
    to the full gain when the modalities interact; that is what Shapley
    averages over.
    """
    v_full = value(FULL)
    v_only_1 = value(frozenset({1}))
    v_only_2 = value(frozenset({2}))
    return {
        "v_full": v_full,
        "v_only_1": v_only_1,
        "v_only_2": v_only_2,
        "drop_1": v_full - v_only_2,
        "drop_2": v_full - v_only_1,
    }
