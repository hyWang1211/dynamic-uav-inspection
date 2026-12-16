"""与训练策略共用巡检环境的在线对比算法。"""

from .rolling import rolling_greedy, rolling_greedy_emergency_first, rolling_opt

BASELINES = {
    "rolling-greedy": rolling_greedy,
    "rolling-greedy-emergency-first": rolling_greedy_emergency_first,
    "rolling-opt": rolling_opt,
}
