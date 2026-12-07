"""Run configuration. `full` is the setting for the real experiments; `quick` is a fast smoke run."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List


@dataclass
class RunConfig:
    dataset: str = "bc"
    data_dir: str = "data"
    out_dir: str = "results"
    mode: str = "full"
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    ablation_seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    rows_per_instance: int = 1000          # rows sampled per episode instance (Adult); BC uses all
    train_pool: int = 150                  # pre-generated training instances
    episodes: int = 800                    # training episodes per agent run
    eval_every: int = 50
    test_seeds: List[int] = field(default_factory=lambda: [100, 101])
    search_len: int = 2                    # exhaustive sequence-search depth (then beam)
    search_beam: int = 10
    search_horizon: int = 6                # sequence length limit (= environment horizon)
    search_topk: int = 10                  # candidates per instance replayed on all instances
    oracle_instances: int = 6              # oracle search is expensive: limited number of test instances
    downstream_rows: int = 4000            # rows of the training split cleaned for downstream utility
    jobs: int = 1                          # parallel training processes
    algos: List[str] = field(default_factory=lambda: ["tabular_q", "dqn", "double_dqn", "dueling_dqn"])
    reward_ablations: List[str] = field(default_factory=lambda: ["no_q", "no_u", "no_l", "no_c", "util_only", "oracle"])
    # reward weights are chosen on validation data: one short DQN run per candidate, best mean validation J wins
    weight_grid: List[dict] = field(default_factory=lambda: [
        {"q": 2.0, "u": 1.5, "l": 2.0, "c": 0.1},
        {"q": 1.0, "u": 1.0, "l": 1.0, "c": 0.1},
        {"q": 2.0, "u": 1.0, "l": 4.0, "c": 0.1},
        {"q": 1.0, "u": 2.0, "l": 2.0, "c": 0.1},
        {"q": 3.0, "u": 1.0, "l": 2.0, "c": 0.05},
    ])
    weight_episodes: int = 300
    weight_seed: int = 99                  # not one of the reported seeds

    def to_dict(self):
        return asdict(self)


def preset(mode: str, **overrides) -> RunConfig:
    if mode == "quick":
        cfg = RunConfig(mode="quick", seeds=[0, 1], ablation_seeds=[0], rows_per_instance=400,
                        train_pool=30, episodes=60, eval_every=20, test_seeds=[100],
                        search_len=1, search_beam=3, search_horizon=3, search_topk=4, oracle_instances=2, downstream_rows=1500,
                        weight_episodes=30)
    else:
        cfg = RunConfig()
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg
