"""Is a puzzle's result a fluke of one random split? Run each random case 20 times with other seeds.

    python -m toogood.repeats
"""

from contextlib import chdir

import numpy as np

from .cases import CASES

RANDOM_CASES = ["01-hotel", "03-voices", "05-patients", "07-genes", "08-parcels", "10-scanners"]


def score_with_seed(path, seed):
    code = path.read_text().replace("random_state=0", f"random_state={seed}").replace("default_rng(0)", f"default_rng({seed})")
    variables = {}
    with chdir(path.parent):
        exec(compile(code, str(path), "exec"), variables)
    return variables["score"]


def main(seeds=20):
    for case in RANDOM_CASES:
        for version in ("broken", "fixed"):
            scores = [score_with_seed(CASES / case / f"{version}.py", seed) for seed in range(seeds)]
            print(f"{case:12} {version:7} average {np.mean(scores):6.1%}, from {min(scores):.1%} to {max(scores):.1%}")


if __name__ == "__main__":
    main()
