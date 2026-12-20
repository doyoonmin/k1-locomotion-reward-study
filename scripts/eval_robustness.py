"""Robustness evaluation: observation noise and random pushes (no retraining, no source edits).

Uses the same models, commands and metrics as eval_deterministic.py.
Run inside the container from /workspace/cyclo_mjlab:
  python logs/eval/eval_robustness.py

Noise: the observation noise used in training.
Push:  the training push event (every 1-3 s, random velocity offset on the root),
       with its velocity range multiplied by `push_scale`.
"""

import copy
import json

import eval_deterministic as ed

CONDITIONS = {  # name: (observation noise, push_scale)
  "clean": (False, 0.0),
  "noise": (True, 0.0),
  "noise_push1": (True, 1.0),
  "noise_push2": (True, 2.0),
  "noise_push3": (True, 3.0),
}

_load_env_cfg = ed.load_env_cfg


def patched_loader(noise, push_scale):
  def load(task, play=True):
    cfg = _load_env_cfg(task, play=True)
    cfg.observations["actor"].enable_corruption = noise
    if push_scale > 0:
      push = copy.deepcopy(_load_env_cfg(task, play=False).events["push_robot"])
      rng = push.params["velocity_range"]
      push.params["velocity_range"] = {
        k: (lo * push_scale, hi * push_scale) for k, (lo, hi) in rng.items()
      }
      cfg.events["push_robot"] = push
    return cfg

  return load


def main():
  device = "cuda:0"
  out = {"config": {"commands": ed.COMMANDS, "envs_per_command": ed.ENVS_PER_CMD,
                    "eval_seed": ed.EVAL_SEED, "steps": ed.STEPS, "warmup_steps": ed.WARMUP,
                    "conditions": CONDITIONS}, "runs": []}
  for cond, (noise, scale) in CONDITIONS.items():
    ed.load_env_cfg = patched_loader(noise, scale)
    env, term, target = ed.make_env(device)
    push = env.cfg.events.get("push_robot")
    print(json.dumps({"condition": cond, "corruption": env.cfg.observations["actor"].enable_corruption,
                      "push": push.params["velocity_range"] if push else None}), flush=True)
    for grp, seed, d in ed.RUNS:
      r = ed.evaluate(env, term, target, ed.ROOT / d, device)
      r.update(group=grp, train_seed=seed, run=d, condition=cond)
      print(json.dumps({"cond": cond, "run": d, "hash": r["init_state_hash"],
                        "overall": r["overall"]}), flush=True)
      out["runs"].append(r)
      (ed.OUT / "eval_robustness.json").write_text(json.dumps(out, indent=1))
    env.close()


if __name__ == "__main__":
  main()
