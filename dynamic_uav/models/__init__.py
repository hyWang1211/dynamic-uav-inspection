"""按实验配置构建自回归指针策略。"""

from dynamic_uav.config import ExperimentConfig

from .flat_policy import FlatPointerPolicy
from .policy import HierarchicalPointerPolicy

PointerPolicy = HierarchicalPointerPolicy | FlatPointerPolicy


def build_policy(cfg: ExperimentConfig) -> PointerPolicy:
    if cfg.model.action_head == "flat":
        return FlatPointerPolicy(cfg)
    return HierarchicalPointerPolicy(cfg)


__all__ = ["FlatPointerPolicy", "HierarchicalPointerPolicy", "PointerPolicy", "build_policy"]

