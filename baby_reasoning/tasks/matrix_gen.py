"""Dynamic generation of digit matrix problems.

Ported and cleaned up from Webb et al. (2023)
https://github.com/taylorwwebb/emergent_analogies_LLM/blob/main/digit_mat/gen_problems.py

All 32 rule types are supported.  Problems are generated one at a time rather
than in bulk, making it easy to create arbitrary numbers of few-shot examples
on demand.
"""

from __future__ import annotations

import random
from copy import deepcopy
from itertools import combinations_with_replacement

import numpy as np

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

RULE_TYPES: list[str] = [
    "row_constant",
    "col_constant",
    "dist3_diag1",
    "dist3_diag2",
    "prog_size1",
    "prog_size2",
    *[f"two_rule_comb{i}" for i in range(6)],
    *[f"three_rule_comb{i}" for i in range(10)],
    "c3_set_union",
    "c2_set_union",
    "c1_set_union",
    "AND",
    "XOR",
    "c3_set_union_permuted",
    "c2_set_union_permuted",
    "c1_set_union_permuted",
    "XOR_permuted",
    "AND_permuted",
]

PERM_INVARIANT: dict[str, bool] = {rt: False for rt in RULE_TYPES}
for _rt in [
    "c3_set_union", "c2_set_union", "c1_set_union",
    "c3_set_union_permuted", "c2_set_union_permuted", "c1_set_union_permuted",
    "AND", "AND_permuted", "XOR", "XOR_permuted",
]:
    PERM_INVARIANT[_rt] = True

# Two-rule and three-rule combination mappings (same order as Webb et al.)
_2RULE_COMBS: list[tuple[int, int]] = list(combinations_with_replacement(range(3), 2))
_3RULE_COMBS: list[tuple[int, int, int]] = list(combinations_with_replacement(range(3), 3))

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_single_problem(
    rule_type: str,
) -> tuple[np.ndarray, list[np.ndarray], int, bool]:
    """Generate one problem for *rule_type*.

    Returns ``(prob, answer_choices, correct_ind, perm_invariant)`` where

    * *prob* is shape ``(3, 3, n_features)`` for numeric types or ``(3, 3)``
      object dtype for logic types.
    * *answer_choices* is a list of 8 numpy arrays.
    * *correct_ind* is 0-7.
    * *perm_invariant* is ``True`` for set-based logic types.
    """
    if rule_type not in PERM_INVARIANT:
        raise ValueError(f"Unknown rule_type: {rule_type!r}")

    perm_inv = PERM_INVARIANT[rule_type]

    if rule_type in _SINGLE_RULE_TYPES:
        prob = _gen_single_rule_prob(rule_type)
        choices, correct_ind = _gen_distractors_numeric(prob)
    elif rule_type.startswith("two_rule_comb"):
        comb_idx = int(rule_type[len("two_rule_comb"):])
        prob = _gen_multi_rule_prob(_2RULE_COMBS[comb_idx])
        choices, correct_ind = _gen_distractors_numeric(prob)
    elif rule_type.startswith("three_rule_comb"):
        comb_idx = int(rule_type[len("three_rule_comb"):])
        prob = _gen_multi_rule_prob(_3RULE_COMBS[comb_idx])
        choices, correct_ind = _gen_distractors_numeric(prob)
    else:
        prob, elements, permute = _gen_logic_prob(rule_type)
        choices, correct_ind = _gen_distractors_logic(prob, elements, permute)

    return prob, choices, correct_ind, perm_inv


def generate_n_problems(
    rule_type: str, n: int
) -> list[tuple[np.ndarray, list[np.ndarray], int, bool]]:
    """Generate *n* problems for *rule_type*.

    For small-pool types (``prog_size2`` has only 4 distinct problems) problems
    may repeat when *n* exceeds the pool size.
    """
    return [generate_single_problem(rule_type) for _ in range(n)]


# ---------------------------------------------------------------------------
# Single-rule problem generators
# ---------------------------------------------------------------------------

_SINGLE_RULE_TYPES = frozenset(
    ["row_constant", "col_constant", "dist3_diag1", "dist3_diag2", "prog_size1", "prog_size2"]
)


def _gen_single_rule_prob(rule_type: str) -> np.ndarray:
    """Return a ``(3, 3, 1)`` array for the given single-rule type."""
    if rule_type == "row_constant":
        return _gen_row_constant()
    if rule_type == "col_constant":
        return _gen_col_constant()
    if rule_type == "dist3_diag1":
        return _gen_dist3(diag=1)
    if rule_type == "dist3_diag2":
        return _gen_dist3(diag=2)
    if rule_type == "prog_size1":
        return _gen_progression(step=1)
    if rule_type == "prog_size2":
        return _gen_progression(step=2)
    raise ValueError(rule_type)


def _three_digits() -> tuple[int, int, int]:
    """Sample 3 distinct digits from 0-9."""
    a, b, c = np.random.choice(10, 3, replace=False)
    return int(a), int(b), int(c)


def _gen_row_constant() -> np.ndarray:
    a, b, c = _three_digits()
    mat = np.array([[a, a, a], [b, b, b], [c, c, c]])
    return np.expand_dims(mat, -1)


def _gen_col_constant() -> np.ndarray:
    a, b, c = _three_digits()
    mat = np.array([[a, b, c], [a, b, c], [a, b, c]])
    return np.expand_dims(mat, -1)


def _gen_dist3(diag: int) -> np.ndarray:
    a, b, c = _three_digits()
    if diag == 1:
        mat = np.array([[a, b, c], [b, c, a], [c, a, b]])
    else:
        mat = np.array([[a, b, c], [c, a, b], [b, c, a]])
    return np.expand_dims(mat, -1)


# All valid size-1 progressions (12 total) and size-2 progressions (4 total)
_PROG1_SEQS: list[list[int]] = (
    [[i + j for j in range(5)] for i in range(6)]
    + [[i + 4 - j for j in range(5)] for i in range(6)]
)
_PROG2_SEQS: list[list[int]] = (
    [[start + j * 2 for j in range(5)] for start in range(2)]
    + [[start + 8 - j * 2 for j in range(5)] for start in range(2)]
)


def _seq_to_mat(seq: list[int]) -> np.ndarray:
    mat = np.array([[seq[0], seq[1], seq[2]],
                    [seq[1], seq[2], seq[3]],
                    [seq[2], seq[3], seq[4]]])
    return np.expand_dims(mat, -1)


def _gen_progression(step: int) -> np.ndarray:
    pool = _PROG1_SEQS if step == 1 else _PROG2_SEQS
    return _seq_to_mat(random.choice(pool))


# ---------------------------------------------------------------------------
# Multi-rule problem generator
# ---------------------------------------------------------------------------

def _gen_base_matrix(base_type: int) -> np.ndarray:
    """Return a ``(3, 3)`` matrix for base type 0=constant, 1=dist3, 2=prog."""
    if base_type == 0:
        # Randomly row or col constant
        if random.random() < 0.5:
            return _gen_row_constant()[:, :, 0]
        else:
            return _gen_col_constant()[:, :, 0]
    elif base_type == 1:
        diag = random.choice([1, 2])
        return _gen_dist3(diag)[:, :, 0]
    else:
        step = random.choice([1, 2])
        return _gen_progression(step)[:, :, 0]


def _gen_multi_rule_prob(comb: tuple[int, ...]) -> np.ndarray:
    """Return a ``(3, 3, n_rules)`` array for the given rule combination."""
    # Shuffle the order in which base types are assigned to feature dimensions
    perm = list(comb)
    random.shuffle(perm)

    layers: list[np.ndarray] = []
    for i, base_type in enumerate(perm):
        while True:
            mat = _gen_base_matrix(base_type)
            # Ensure each new layer differs from all previous layers
            if all(not np.array_equal(mat, prev) for prev in layers):
                layers.append(mat)
                break

    return np.stack(layers, axis=2)


# ---------------------------------------------------------------------------
# Logic problem generators
# ---------------------------------------------------------------------------

def _arr(*vals: int) -> np.ndarray:
    """Helper: build a small 1D int array."""
    return np.array(vals, dtype=int)


def _gen_logic_prob(
    rule_type: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(prob, elements, permute)`` for a logic problem.

    *elements* are the unique digits used (needed for distractor generation).
    *permute* controls whether element order within cells is shuffled.
    """
    permute = rule_type.endswith("_permuted")
    base = rule_type.removesuffix("_permuted")

    if base == "c3_set_union":
        return _gen_c3_set_union(permute)
    if base == "c2_set_union":
        return _gen_c2_set_union(permute)
    if base == "c1_set_union":
        return _gen_c1_set_union(permute)
    if base == "AND":
        return _gen_and(permute)
    if base == "XOR":
        return _gen_xor(permute)
    raise ValueError(rule_type)


def _four_digits() -> np.ndarray:
    perm = np.random.choice(10, 4, replace=False)
    return perm.astype(int)


def _five_digits() -> np.ndarray:
    perm = np.random.choice(10, 5, replace=False)
    return perm.astype(int)


def _maybe_shuffle(arr: list[int], permute: bool) -> np.ndarray:
    if permute:
        arr = list(arr)
        random.shuffle(arr)
    return np.array(arr, dtype=int)


def _gen_c3_set_union(permute: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """c3 = c1 ∪ c2 (third column = union of first two)."""
    e = _four_digits()
    a, b, c, d = e[0], e[1], e[2], e[3]
    cells = [
        [_arr(a, -1),     _arr(c, -1),     _arr(a, c)        ],
        [_arr(-1, b),     _arr(-1, d),     _arr(b, d)        ],
        [_arr(a, b),      _arr(c, d),      _arr(a, b, c, d)  ],
    ]
    if permute:
        cells = [[_shuffled(cell) for cell in row] for row in cells]
    return _make_logic_prob(cells), e, permute


def _gen_c2_set_union(permute: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """c2 = c1 ∪ c3 (second column = union of first and third)."""
    e = _four_digits()
    a, b, c, d = e[0], e[1], e[2], e[3]
    cells = [
        [_arr(-1, b),        _arr(-1, b, c, -1),              _arr(c, -1)        ],
        [_arr(a, b),         _arr(a, b, c, d),                _arr(c, d)         ],
        [_arr(a, -1),        _arr(a, -1, -1, d),              _arr(-1, d)        ],
    ]
    if permute:
        cells = [[_shuffled(cell) for cell in row] for row in cells]
    return _make_logic_prob(cells), e, permute


def _gen_c1_set_union(permute: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """c1 = c2 ∪ c3 (first column = union of second and third)."""
    e = _four_digits()
    a, b, c, d = e[0], e[1], e[2], e[3]
    cells = [
        [_arr(a, b, c, d),        _arr(a, b),    _arr(c, d)     ],
        [_arr(-1, b, -1, d),      _arr(-1, b),   _arr(-1, d)    ],
        [_arr(a, -1, c, -1),      _arr(a, -1),   _arr(c, -1)    ],
    ]
    if permute:
        cells = [[_shuffled(cell) for cell in row] for row in cells]
    return _make_logic_prob(cells), e, permute


def _gen_and(permute: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """AND: the element appearing in every cell is the correct answer."""
    e = _five_digits()
    a, b, c, d, f = e[0], e[1], e[2], e[3], e[4]
    cells = [
        [_arr(a, c, f),   _arr(b, c, f),   _arr(c, f)   ],
        [_arr(a, c, d),   _arr(b, c, d),   _arr(c, d)   ],
        [_arr(a, c, -1),  _arr(b, c, -1),  _arr(c)      ],
    ]
    if permute:
        cells = [[_shuffled(cell) for cell in row] for row in cells]
        # Permuted AND: correct answer cell becomes empty
        cells[2][2] = np.array([], dtype=int)
    return _make_logic_prob(cells), e, permute


def _gen_xor(permute: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """XOR: symmetric difference of the two column sets."""
    e = _four_digits()
    a, b, c, d = e[0], e[1], e[2], e[3]
    cells = [
        [_arr(a, b),   _arr(a, c),   _arr(b, c)   ],
        [_arr(a, c),   _arr(d, a),   _arr(c, d)   ],
        [_arr(b, c),   _arr(c, d),   _arr(b, d)   ],
    ]
    if permute:
        cells = [[_shuffled(cell) for cell in row] for row in cells]
    return _make_logic_prob(cells), e, permute


def _shuffled(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    np.random.shuffle(out)
    return out


def _make_logic_prob(cells: list[list[np.ndarray]]) -> np.ndarray:
    """Build a ``(3, 3)`` object array from a 3×3 list of numpy arrays."""
    prob = np.empty((3, 3), dtype=object)
    for r in range(3):
        for c in range(3):
            prob[r][c] = cells[r][c]
    return prob


# ---------------------------------------------------------------------------
# Distractor generators
# ---------------------------------------------------------------------------

def _gen_distractors_numeric(
    prob: np.ndarray,
) -> tuple[list[np.ndarray], int]:
    """Generate 7 distractors for a single numeric problem and return
    ``(answer_choices_8, correct_ind)``."""
    n_features = prob.shape[-1]
    methods = [
        "other_element", "other_element_transformed",
        "correct_answer_transformed", "previous_distractor_transformed",
        "random_new_element",
    ]
    if n_features > 1:
        methods.extend([
            "correct_answer_permuted", "other_element_permuted",
            "previous_distractor_permuted", "combination_other_elements",
            "combination_previous_distractors",
        ])

    transformations = np.array([1, 2, -1, -2])
    correct = prob[2, 2, :].copy()
    flat = prob.reshape(9, n_features)
    others = flat[:-1].copy()
    # Filter out cells identical to the correct answer
    others = others[~np.all(others == correct[None], axis=1)]

    distractors: list[np.ndarray] = []
    for _ in range(7):
        valid = False
        while not valid:
            method = random.choice(methods)
            d = _make_numeric_distractor(method, correct, others, distractors, transformations, n_features)
            if d is None:
                continue
            if np.all(d >= 0) and np.all(d <= 9) and not np.all(d == correct):
                if not any(np.all(prev == d) for prev in distractors):
                    distractors.append(d)
                    valid = True

    choices = distractors + [correct]
    shuffled = list(range(8))
    random.shuffle(shuffled)
    correct_ind = shuffled.index(7)
    return [choices[i] for i in shuffled], correct_ind


def _make_numeric_distractor(
    method: str,
    correct: np.ndarray,
    others: np.ndarray,
    prev: list[np.ndarray],
    transforms: np.ndarray,
    n_features: int,
) -> np.ndarray | None:
    trs = transforms.copy()
    np.random.shuffle(trs)

    if method == "other_element":
        idx = np.random.randint(len(others))
        return others[idx].copy()

    if method == "other_element_transformed":
        idx = np.random.randint(len(others))
        d = others[idx].copy()
        dim = np.random.randint(n_features)
        d[dim] += trs[0]
        return d

    if method == "correct_answer_transformed":
        d = correct.copy()
        dim = np.random.randint(n_features)
        d[dim] += trs[0]
        return d

    if method == "previous_distractor_transformed":
        if not prev:
            return np.full(n_features, -1, dtype=int)
        d = random.choice(prev).copy()
        dim = np.random.randint(n_features)
        d[dim] += trs[0]
        return d

    if method == "random_new_element":
        return np.random.randint(0, 10, size=n_features)

    if method == "correct_answer_permuted":
        perm = list(range(n_features))
        random.shuffle(perm)
        if perm == list(range(n_features)):
            perm = perm[1:] + perm[:1]
        return correct[perm].copy()

    if method == "other_element_permuted":
        idx = np.random.randint(len(others))
        d = others[idx].copy()
        perm = list(range(n_features))
        random.shuffle(perm)
        return d[perm]

    if method == "previous_distractor_permuted":
        if not prev:
            return np.full(n_features, -1, dtype=int)
        d = random.choice(prev).copy()
        perm = list(range(n_features))
        random.shuffle(perm)
        return d[perm]

    if method == "combination_other_elements":
        return np.array([others[np.random.randint(len(others))][dim] for dim in range(n_features)])

    if method == "combination_previous_distractors":
        if len(prev) < 2:
            return np.full(n_features, -1, dtype=int)
        return np.array([random.choice(prev)[dim] for dim in range(n_features)])

    return None


def _gen_distractors_logic(
    prob: np.ndarray,
    elements: np.ndarray,
    permute: bool = False,
) -> tuple[list[np.ndarray], int]:
    """Generate 7 distractors for a logic problem.

    *elements*: the unique digits used in this problem.
    *permute*: if True, shuffle element order within each answer choice.
    """
    correct_raw = prob[2, 2]
    correct = np.array([v for v in correct_raw if v != -1], dtype=int)

    # Build all non-empty subsets of elements (including the empty set)
    all_subsets: list[list[int]] = [[]]
    for size in range(1, len(elements) + 1):
        for subset in combinations(elements.tolist(), size):
            all_subsets.append(list(subset))

    # Remove the correct answer
    valid_subsets = [
        s for s in all_subsets
        if not (len(s) == len(correct) and np.all(np.sort(s) == np.sort(correct)))
    ]

    random.shuffle(valid_subsets)
    distractor_sets = valid_subsets[:7]
    # Fill with extra shuffled subsets if not enough unique ones
    while len(distractor_sets) < 7:
        distractor_sets.append(list(correct))

    choices_raw = distractor_sets + [correct.tolist()]
    shuffled = list(range(8))
    random.shuffle(shuffled)
    correct_ind = shuffled.index(7)

    if permute:
        result = []
        for i in shuffled:
            c = list(choices_raw[i])
            random.shuffle(c)
            result.append(np.array(c, dtype=int))
    else:
        # Sort elements by order of appearance in the problem
        appearance_order = _appearance_order(prob, elements)
        result = []
        for i in shuffled:
            c = sorted(choices_raw[i], key=lambda v: appearance_order.get(v, 999))
            result.append(np.array(c, dtype=int))

    return result, correct_ind


def _appearance_order(prob: np.ndarray, elements: np.ndarray) -> dict[int, int]:
    """Map each element to its first-appearance index (row-major) in the problem."""
    order: dict[int, int] = {}
    idx = 0
    for r in range(3):
        for c in range(3):
            cell = prob[r][c]
            for v in cell:
                if v != -1 and v not in order:
                    order[int(v)] = idx
                    idx += 1
    return order


# Re-export combinations for use within this module
from itertools import combinations
