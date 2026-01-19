#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ac_solver.agents.utils import load_initial_states_from_text_file
from ac_solver.envs.ac_moves import ACMove
from ac_solver.envs.utils import change_max_relator_length_of_presentation
from ac_solver.search.breadth_first import bfs
from ac_solver.search.greedy import greedy_search


def _word_lengths(presentation: np.ndarray) -> list[int]:
    max_relator_length = len(presentation) // 2
    return [
        int(np.count_nonzero(presentation[:max_relator_length])),
        int(np.count_nonzero(presentation[max_relator_length:])),
    ]


def _rollout_states(
    presentation: np.ndarray, path: list[tuple[int, int]], cyclical: bool
) -> tuple[list[np.ndarray], list[int]]:
    state = np.array(presentation, dtype=np.int8)
    max_relator_length = len(state) // 2
    lengths = _word_lengths(state)
    states: list[np.ndarray] = []
    actions: list[int] = []

    for action, _ in path[1:]:
        states.append(state.copy())
        actions.append(int(action))
        state, lengths = ACMove(
            move_id=action,
            presentation=state,
            max_relator_length=max_relator_length,
            lengths=lengths,
            cyclical=cyclical,
        )

    return states, actions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate demo transitions using greedy/BFS search.")
    parser.add_argument(
        "--states",
        choices=["all", "solved"],
        default="all",
        help="which Miller-Schupp presentations to use",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="limit the number of presentations (0 means no limit)",
    )
    parser.add_argument(
        "--search",
        choices=["greedy", "bfs"],
        default="greedy",
        help="search strategy for demonstrations",
    )
    parser.add_argument(
        "--max-relator-length",
        type=int,
        default=36,
        help="target max relator length (0 keeps original)",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=100000,
        help="maximum nodes to explore during search",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="random seed for shuffling presentations",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="shuffle presentations before sampling",
    )
    parser.add_argument(
        "--cyclical",
        action="store_true",
        help="use cyclic reduction after moves",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/demos/greedy_demos.npz",
        help="output path for the demo dataset",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print search progress",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    presentations = load_initial_states_from_text_file(args.states)
    if args.shuffle:
        rng.shuffle(presentations)
    if args.limit > 0:
        presentations = presentations[: args.limit]

    search_fn = greedy_search if args.search == "greedy" else bfs

    all_states: list[np.ndarray] = []
    all_actions: list[int] = []
    solved = 0
    attempted = 0

    for presentation in presentations:
        attempted += 1
        presentation_arr = np.array(presentation, dtype=np.int8)
        if args.max_relator_length > 0:
            presentation_arr = change_max_relator_length_of_presentation(
                presentation_arr.tolist(), args.max_relator_length
            )
        success, path = search_fn(
            presentation=presentation_arr,
            max_nodes_to_explore=args.max_nodes,
            verbose=args.verbose,
            cyclically_reduce_after_moves=args.cyclical,
        )
        if not success or not path:
            continue

        solved += 1
        states, actions = _rollout_states(presentation_arr, path, args.cyclical)
        all_states.extend(states)
        all_actions.extend(actions)

    if not all_states:
        raise SystemExit("No demonstrations generated. Try increasing --max-nodes.")

    states_arr = np.stack(all_states, axis=0).astype(np.int8)
    actions_arr = np.asarray(all_actions, dtype=np.int64)

    meta = {
        "states_type": args.states,
        "search": args.search,
        "max_nodes": args.max_nodes,
        "max_relator_length": args.max_relator_length,
        "seed": args.seed,
        "shuffle": args.shuffle,
        "cyclical": args.cyclical,
        "attempted": attempted,
        "solved": solved,
        "transitions": len(all_actions),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, states=states_arr, actions=actions_arr, meta=json.dumps(meta))

    print(
        f"Wrote {len(all_actions)} transitions from {solved}/{attempted} presentations to {out_path}"
    )


if __name__ == "__main__":
    main()
