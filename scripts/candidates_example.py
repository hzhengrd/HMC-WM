"""Generate the eight candidate schedules of one decision point and convert them to HMC-Bench input tensors.

The decision state below is a small example; in practice the ready operations, free workers, qualifications and
resource availability come from the shop-floor state at the decision point.

  python scripts/candidates_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmcwm.candidates import enumerate_dispatches, generate_candidates, plan_tensors  # noqa: E402

ready_operations = [(1, 1), (0, 4)]            # (batch, stage): a logistic step of batch 1, processing of batch 0
free_workers = [1, 2, 3, 4]
skills = {0: {1: 0.9, 4: 0.8}, 1: {1: 0.7, 4: 0.6}, 2: {1: 0.4, 4: 0.9}, 3: {1: 0.8, 4: 0.3}, 4: {1: 0.6, 4: 0.7}}
dispatches = enumerate_dispatches(ready_operations, free_workers,
                                  qualified=lambda w, s: skills[w].get(s, 0.0) >= 0.5,
                                  free_stations=lambda s: True, free_agvs=[0, 1], free_gantries=1)
fatigue_proxy = {1: 0.21, 2: 0.47, 3: 0.12, 4: 0.30}

plans = generate_candidates(dispatches, free_workers, fatigue_proxy, target_stage=1, horizon=6, count=8)
for k, plan in enumerate(plans):
    steps = []
    for action in plan:
        if action.kind == "dispatch":
            steps.append(f"W{action.worker}->o{action.operation}" + ("" if action.agv is None else f"+AGV{action.agv}"))
        elif action.kind == "rest":
            steps.append(f"W{action.worker} rest")
        else:
            steps.append("-")
    print(f"candidate {k + 1}: " + "  ".join(steps))
tensors = plan_tensors(plans[0])
print({name: value.shape for name, value in tensors.items()})
