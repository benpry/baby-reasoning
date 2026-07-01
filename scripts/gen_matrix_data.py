"""Regenerate both matrix data files from scratch.

Usage::

    python scripts/gen_matrix_data.py
    python scripts/gen_matrix_data.py --n-probs 200 --seed 42
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from baby_reasoning import DATA_DIR
from baby_reasoning.tasks import matrix_easy_gen, matrix_gen


@dataclass
class Config:
    """Regenerate matrix data files from scratch."""

    n_probs: int = 100
    """Number of problems per rule type for all_problems.npz."""

    matrix_output: Path = DATA_DIR / "matrix" / "all_problems.npz"
    """Output path for the standard matrix NPZ file."""

    matrix_easy_output: Path = DATA_DIR / "matrix_easy" / "tasks.json"
    """Output path for the matrix_easy JSON file."""

    seed: int | None = None
    """Random seed for reproducibility (None = no fixed seed)."""


def _build_npz(n_probs: int) -> dict:
    """Generate n_probs problems per rule type; return the all_problems dict."""
    all_problems: dict = {}
    for rule_type in matrix_gen.RULE_TYPES:
        problems = matrix_gen.generate_n_problems(rule_type, n_probs)
        probs = np.empty(n_probs, dtype=object)
        choices_arr = np.empty(n_probs, dtype=object)
        correct_inds = np.empty(n_probs, dtype=int)
        for i, (prob, choices, ci, _) in enumerate(problems):
            probs[i] = prob
            choices_arr[i] = np.array(choices, dtype=object)
            correct_inds[i] = ci
        all_problems[rule_type] = {
            "prob": probs,
            "answer_choices": choices_arr,
            "correct_ind": correct_inds,
            "perm_invariant": matrix_gen.PERM_INVARIANT[rule_type],
        }
    return all_problems


def _build_json(n_probs: int) -> dict:
    """Generate n_probs problems per task type; return the tasks JSON dict."""
    tasks = []
    for task_type in matrix_easy_gen.TASK_TYPES:
        for _ in range(n_probs):
            matrix, options, correct_idx, _ = matrix_easy_gen.generate_single_problem(task_type)
            tasks.append({
                "task_type": task_type,
                "matrix": matrix,
                "answer_options": options,
                "correct_index": correct_idx,
            })
    return {"tasks": tasks}


def run(cfg: Config) -> None:
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    cfg.matrix_output.parent.mkdir(parents=True, exist_ok=True)
    cfg.matrix_easy_output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating {cfg.n_probs} problems per type for {cfg.matrix_output} ...")
    all_problems = _build_npz(cfg.n_probs)
    np.savez(cfg.matrix_output, all_problems=np.array(all_problems, dtype=object))
    total_matrix = sum(len(v["prob"]) for v in all_problems.values())
    print(f"  Wrote {total_matrix} problems across {len(all_problems)} rule types.")

    print(f"Generating {cfg.n_probs} problems per type for {cfg.matrix_easy_output} ...")
    tasks_data = _build_json(cfg.n_probs)
    with open(cfg.matrix_easy_output, "w") as f:
        json.dump(tasks_data, f, indent=2)
    print(f"  Wrote {len(tasks_data['tasks'])} problems across "
          f"{len(matrix_easy_gen.TASK_TYPES)} task types.")


if __name__ == "__main__":
    run(tyro.cli(Config))
