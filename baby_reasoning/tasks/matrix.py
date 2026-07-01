from __future__ import annotations

import random

import numpy as np

from baby_reasoning import DATA_DIR
from baby_reasoning.tasks.base import ModelResponse, Stimulus, Task

# Default number of problems reserved at the end of each type for few-shot examples.
_DEFAULT_N_EXAMPLES = 3
# Number of canonical test stimuli taken from the start of each type.
_N_CANONICAL_PER_TYPE = 5


def _format_cell(cell) -> str:
    """Format a cell (numpy array) as space-separated integers, filtering -1 sentinels."""
    if isinstance(cell, np.ndarray):
        values = [int(v) for v in cell.flat if int(v) != -1]
    else:
        val = int(cell)
        values = [val] if val != -1 else []
    return " ".join(str(v) for v in values)


def _prob_to_query(prob) -> str:
    """Convert a (3, 3, ...) problem array to a text grid.

    The bottom-right cell is omitted and the prompt ends with '[', following
    the presentation format of Webb et al. (2023): the model is expected to
    complete the open bracket with the missing cell's content.
    """
    rows = []
    for r in range(3):
        cells = []
        for c in range(3):
            if r == 2 and c == 2:
                cells.append("[")
            else:
                cells.append("[" + _format_cell(prob[r][c]) + "]")
        rows.append(" ".join(cells))
    return "\n".join(rows)


def _answer_is_empty(choice) -> bool:
    """Return True if the correct answer is the empty set (cannot test via free generation)."""
    if isinstance(choice, np.ndarray):
        return len([v for v in choice.flat if int(v) != -1]) == 0
    return False


def _random_distractor(n_tokens: int, exclude: set[str]) -> str:
    """Generate a random distractor with n_tokens space-separated digits (0-9)."""
    while True:
        candidate = " ".join(str(random.randint(0, 9)) for _ in range(n_tokens))
        if candidate not in exclude:
            return candidate


def _format_answer(choice) -> str:
    """Format an answer choice as space-separated integers, filtering -1 sentinels."""
    if isinstance(choice, np.ndarray):
        values = [int(v) for v in choice.flat if int(v) != -1]
    else:
        val = int(choice)
        values = [val] if val != -1 else []
    return " ".join(str(v) for v in values)


class MatrixTask(Task):
    """Digit Matrices task from Webb et al. (2023).

    Problems are 3×3 grids of digit tokens governed by the same rule structure
    as Raven's Standard Progressive Matrices.  Each cell is presented as a
    bracketed sequence, e.g. ``[5 9 3]``.  The bottom-right cell is missing;
    the prompt ends with an open bracket ``[`` and the model is expected to
    generate the cell content followed by ``]``.

    Rule types (31 total):
    - Transformation: constant (row/col), distribution-of-3 (2 diagonals),
      progression (+1 / +2), and all 2- and 3-rule combinations thereof.
    - Logic: OR (set union, 3 column variants), AND, XOR, and spatially
      permuted versions of each.

    Scoring:
    - Transformation problems: exact digit order required.
    - Logic problems: set-based matching (``perm_invariant=True`` in the npz).
    """

    _DATA_PATH = DATA_DIR / "matrix" / "all_problems.npz"

    def _load(self) -> dict:
        d = np.load(self._DATA_PATH, allow_pickle=True)
        return d["all_problems"].item()

    def _make_stimulus(
        self,
        prob,
        answer_choices,
        correct_ind: int,
        rule_type: str,
        perm_invariant: bool,
        fs_data: dict,
        n_examples: int = _DEFAULT_N_EXAMPLES,
    ) -> Stimulus:
        n = len(fs_data["prob"])
        fs_indices = range(n - n_examples, n)
        query = _prob_to_query(prob)
        expected = _format_answer(answer_choices[correct_ind])
        n_tokens = len(expected.split())
        distractors = [
            _format_answer(c)
            for i, c in enumerate(answer_choices)
            if i != correct_ind and len(_format_answer(c).split()) == n_tokens
        ][:3]
        seen = {expected} | set(distractors)
        while len(distractors) < 3:
            d = _random_distractor(n_tokens, seen)
            distractors.append(d)
            seen.add(d)
        choices = distractors + [expected]
        examples = [
            (
                _prob_to_query(fs_data["prob"][i]),
                _format_answer(
                    fs_data["answer_choices"][i][int(fs_data["correct_ind"][i])]
                ),
            )
            for i in fs_indices
        ]
        return Stimulus(
            query=query,
            expected=expected,
            few_shot_examples=examples,
            metadata={"rule_type": rule_type, "perm_invariant": bool(perm_invariant)},
            answer_choices=choices,
        )

    def canonical_stimuli(self) -> list[Stimulus]:
        all_problems = self._load()
        stimuli = []
        for rule_type, data in all_problems.items():
            n_test = len(data["prob"]) - _DEFAULT_N_EXAMPLES
            added = 0
            for i in range(n_test):
                if added >= _N_CANONICAL_PER_TYPE:
                    break
                correct = data["answer_choices"][i][int(data["correct_ind"][i])]
                if _answer_is_empty(correct):
                    continue
                stimuli.append(
                    self._make_stimulus(
                        data["prob"][i],
                        data["answer_choices"][i],
                        int(data["correct_ind"][i]),
                        rule_type,
                        data["perm_invariant"],
                        data,
                    )
                )
                added += 1
        return stimuli

    def all_stimuli(self) -> list[Stimulus]:
        all_problems = self._load()
        stimuli = []
        for rule_type, data in all_problems.items():
            n_test = len(data["prob"]) - _DEFAULT_N_EXAMPLES
            for i in range(n_test):
                correct = data["answer_choices"][i][int(data["correct_ind"][i])]
                if _answer_is_empty(correct):
                    continue
                stimuli.append(
                    self._make_stimulus(
                        data["prob"][i],
                        data["answer_choices"][i],
                        int(data["correct_ind"][i]),
                        rule_type,
                        data["perm_invariant"],
                        data,
                    )
                )
        return stimuli

    def generate_stimulus(self, n_examples: int = _DEFAULT_N_EXAMPLES) -> Stimulus:
        from baby_reasoning.tasks import matrix_gen

        # Exclude AND_permuted: its correct answer is always the empty set.
        valid_types = [rt for rt in matrix_gen.RULE_TYPES if rt != "AND_permuted"]
        rule_type = random.choice(valid_types)
        perm_invariant = matrix_gen.PERM_INVARIANT[rule_type]
        # Generate n_examples + 1 problems: last is the test, rest are few-shot.
        problems = matrix_gen.generate_n_problems(rule_type, n_examples + 1)
        fs_problems = problems[:n_examples]
        prob, answer_choices, correct_ind, _ = problems[-1]
        query = _prob_to_query(prob)
        expected = _format_answer(answer_choices[correct_ind])
        n_tokens = len(expected.split())
        distractors = [
            _format_answer(c)
            for i, c in enumerate(answer_choices)
            if i != correct_ind and len(_format_answer(c).split()) == n_tokens
        ][:3]
        seen = {expected} | set(distractors)
        while len(distractors) < 3:
            d = _random_distractor(n_tokens, seen)
            distractors.append(d)
            seen.add(d)
        examples = [
            (_prob_to_query(p), _format_answer(cs[ci]))
            for p, cs, ci, _ in fs_problems
        ]
        return Stimulus(
            query=query,
            expected=expected,
            few_shot_examples=examples,
            metadata={"rule_type": rule_type, "perm_invariant": perm_invariant},
            answer_choices=distractors + [expected],
        )

    def format_completion(self, stimulus: Stimulus, choice: str) -> str:
        return choice + "]"

    def score(self, response: ModelResponse, stimulus: Stimulus) -> bool:
        # Extract just the first cell content (before the closing ])
        text = response.text.split("]")[0].strip()
        expected = stimulus.expected.strip()
        if stimulus.metadata.get("perm_invariant", False):
            return set(text.split()) == set(expected.split())
        return text == expected

    def build_prompt(self, stimulus: Stimulus, n_examples: int) -> str:
        """Return the prompt for this stimulus.

        n_examples=0: the raw grid ending with ``[`` (following Webb et al. 2023).
        n_examples>0: completed example grids (answer filled in) prepended, then
        the test grid ending with ``[``.

        When n_examples exceeds the stored few_shot_examples, additional examples
        are loaded from the data for the same rule type.
        """
        if n_examples > 0:
            examples = list(stimulus.few_shot_examples[:n_examples])
            n_extra = n_examples - len(examples)
            if n_extra > 0:
                rule_type = stimulus.metadata.get("rule_type")
                if rule_type is not None and rule_type != "AND_permuted":
                    from baby_reasoning.tasks import matrix_gen
                    for prob, choices, ci, _ in matrix_gen.generate_n_problems(rule_type, n_extra):
                        if not _answer_is_empty(choices[ci]):
                            examples.append((_prob_to_query(prob), _format_answer(choices[ci])))
            parts = []
            for ex_query, ex_answer in examples[:n_examples]:
                # Fill in the answer to create a complete grid as context
                parts.append(ex_query + ex_answer + "]")
                parts.append("")
            parts.append(stimulus.query)
            return "\n".join(parts)
        return stimulus.query
