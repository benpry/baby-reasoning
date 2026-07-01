"""Dynamic problem generator for the six matrix_easy task types.

Each generator produces (matrix_3x3, answer_options_4, correct_index, perm_invariant)
where matrix_3x3 has None at position [2][2] (the missing cell), matching the JSON format
used by MatrixEasyTask.
"""
from __future__ import annotations

import random

TASK_TYPES: list[str] = [
    "constancy",
    "pattern",
    "pattern_tuple",
    "progression",
    "logic_and",
    "logic_or_tuple",
]

PERM_INVARIANT: dict[str, bool] = {t: t == "logic_and" for t in TASK_TYPES}

_DIGITS = list(range(10))


def generate_single_problem(task_type: str) -> tuple[list, list, int, bool]:
    """Return (matrix_3x3_with_None_at_2_2, answer_options_4, correct_index, perm_invariant)."""
    generators = {
        "constancy": _gen_constancy,
        "pattern": _gen_pattern,
        "pattern_tuple": _gen_pattern_tuple,
        "progression": _gen_progression,
        "logic_and": _gen_logic_and,
        "logic_or_tuple": _gen_logic_or_tuple,
    }
    if task_type not in generators:
        raise ValueError(f"Unknown task type: {task_type!r}. Must be one of {TASK_TYPES}")
    return generators[task_type]()


def _shuffle_options(answer, distractors: list) -> tuple[list, int]:
    """Shuffle answer + distractors; return (shuffled_options, correct_index)."""
    options = [answer] + distractors
    random.shuffle(options)
    correct_idx = next(i for i, opt in enumerate(options) if opt == answer)
    return options, correct_idx


def _gen_constancy() -> tuple[list, list, int, bool]:
    """All nine cells share the same digit."""
    v = random.choice(_DIGITS)
    matrix = [[v, v, v], [v, v, v], [v, v, None]]
    distractors = random.sample([x for x in _DIGITS if x != v], 3)
    options, idx = _shuffle_options(v, distractors)
    return matrix, options, idx, False


def _gen_pattern() -> tuple[list, list, int, bool]:
    """Col 0 = A; cols 1–2 = B."""
    a, b = random.sample(_DIGITS, 2)
    matrix = [[a, b, b], [a, b, b], [a, b, None]]
    distractors = random.sample([x for x in _DIGITS if x != b], 3)
    options, idx = _shuffle_options(b, distractors)
    return matrix, options, idx, False


def _gen_pattern_tuple() -> tuple[list, list, int, bool]:
    """Diagonal cells hold singleton [S]; off-diagonal cells hold pair [A, B]."""
    s, a, b = random.sample(_DIGITS, 3)
    pair = [a, b]
    matrix = [
        [[s], pair, pair],
        [pair, [s], pair],
        [pair, pair, None],
    ]
    # Correct = [s]. Distractors: 2 wrong singletons + 1 wrong pair.
    wrong_singles = random.sample([x for x in _DIGITS if x != s], 2)
    wp_a, wp_b = random.sample([x for x in _DIGITS if x != a and x != b], 2)
    distractors = [[wrong_singles[0]], [wrong_singles[1]], [wp_a, wp_b]]
    options, idx = _shuffle_options([s], distractors)
    return matrix, options, idx, False


def _gen_progression() -> tuple[list, list, int, bool]:
    """Each row is arithmetic +1; rows 1 and 2 share their first two elements."""
    # Keep start values in 0–7 so all cells stay within 0–9.
    v1, v2 = random.sample(range(8), 2)
    matrix = [
        [v1, v1 + 1, v1 + 2],
        [v2, v2 + 1, v2 + 2],
        [v2, v2 + 1, None],
    ]
    answer = v2 + 2
    # Distractors drawn from nearby values.
    distractor_set = {v2, v2 + 1, v1 + 2} - {answer}
    distractors = list(distractor_set)
    used = {answer} | distractor_set
    while len(distractors) < 3:
        r = random.choice([x for x in range(15) if x not in used])
        distractors.append(r)
        used.add(r)
    options, idx = _shuffle_options(answer, distractors[:3])
    return matrix, options, idx, False


def _gen_logic_and() -> tuple[list, list, int, bool]:
    """Col 2 = [col0_value, col1_value] for each row (perm-invariant)."""
    a0, b0, a1, b1, a2, b2 = random.sample(_DIGITS, 6)
    matrix = [
        [[a0], [b0], [a0, b0]],
        [[a1], [b1], [a1, b1]],
        [[a2], [b2], None],
    ]
    answer = [a2, b2]
    # Four remaining digits supply the distractor components.
    remaining = random.sample([x for x in _DIGITS if x not in {a0, b0, a1, b1, a2, b2}], 4)
    w0, w1, w2, w3 = remaining
    distractors = [[a2, w0], [w1, b2], [w2, w3]]
    options, idx = _shuffle_options(answer, distractors)
    return matrix, options, idx, True


def _gen_logic_or_tuple() -> tuple[list, list, int, bool]:
    """Col 2 = the element shared between the two-element tuples in cols 0 and 1."""
    # Use 9 distinct digits: 3 per row (X_i, S_i, Y_i where S_i is shared).
    vals = random.sample(_DIGITS, 9)
    x0, s0, y0 = vals[0:3]
    x1, s1, y1 = vals[3:6]
    x2, s2, y2 = vals[6:9]
    matrix = [
        [[x0, s0], [y0, s0], [s0]],
        [[x1, s1], [y1, s1], [s1]],
        [[x2, s2], [y2, s2], None],
    ]
    answer = s2
    # Distractors: the two non-shared values from row 2 + one unused digit.
    unused = [v for v in _DIGITS if v not in set(vals)]
    third = random.choice(unused) if unused else random.choice(
        [v for v in _DIGITS if v not in {s2, x2, y2}]
    )
    options, idx = _shuffle_options(answer, [x2, y2, third])
    return matrix, options, idx, False
