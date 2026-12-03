"""Reproduce public action trajectories and optionally replay them in P1."""
import argparse
import json
from pathlib import Path

from . import p1_adapter


def example(split, seed, flawed):
    spec = {"split": split, "seed": seed}
    episode = p1_adapter.build(spec)
    steps = []
    while not episode.done:
        obs = episode.observe()
        action = episode.reference()
        if flawed and not steps:
            action = (action + 1) % len(obs["actions"])
        steps.append({"observation": obs, "action": action})
        episode.step(action)
    return {"group": episode.group, "spec": spec, "steps": steps, "outcome": episode.verify()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/p1/trajectories.json"))
    parser.add_argument("--check-p1", action="store_true", help="Requires the P1 verirl package on the import path")
    args = parser.parse_args()
    public = [example("train", 7, flawed) for flawed in (False, True)]
    if args.check_p1:
        from verirl.core import register, replay, run_episode, scenario
        register("p5_research", "qlab.p1_adapter")
        for item in public:
            actions = iter(step["action"] for step in item["steps"])
            trace = run_episode(scenario("p5_research", **item["spec"]), lambda obs: next(actions))
            if not replay(trace) or trace["steps"] != item["steps"] or trace["outcome"] != item["outcome"]:
                raise ValueError("P1 replay disagrees with the P5 trajectory")
        print("Both public action trajectories replayed in P1.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(public, allow_nan=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
