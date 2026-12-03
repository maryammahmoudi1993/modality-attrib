"""Exact Shapley values for two modalities.

With players {1, 2} and coalition value v:

    phi_1 = 1/2 * [ v({1}) - v({})  +  v({1,2}) - v({2}) ]
    phi_2 = 1/2 * [ v({2}) - v({})  +  v({1,2}) - v({1}) ]

Efficiency holds by construction: phi_1 + phi_2 = v({1,2}) - v({}).
"""

from attrib.value import ValueFn

EMPTY = frozenset()
FULL = frozenset({1, 2})


def shapley_two(value: ValueFn) -> dict[str, float]:
    v_empty = value(EMPTY)
    v_1 = value(frozenset({1}))
    v_2 = value(frozenset({2}))
    v_full = value(FULL)
    return {
        "phi_1": 0.5 * ((v_1 - v_empty) + (v_full - v_2)),
        "phi_2": 0.5 * ((v_2 - v_empty) + (v_full - v_1)),
        "v_empty": v_empty,
        "v_1": v_1,
        "v_2": v_2,
        "v_full": v_full,
    }
