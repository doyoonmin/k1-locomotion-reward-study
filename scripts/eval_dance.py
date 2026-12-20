"""Evaluate the trained K1 Rev2 Dance1 tracking policy over one 6 s clip (no source edits).

Run inside the container from /workspace/cyclo_mjlab:
  python logs/eval/eval_dance.py

The environment teleports the robot back to the reference start when the clip ends,
so success is counted per clip: every env starts at frame 0 and must reach the last
frame without triggering a training termination (height / tilt / end-body deviation).
"""
import copy, json, subprocess, sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import torch
import source.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from scripts.reinforcement_learning.cli import load_rl_cfg

TASK = "Cyclo-BeyondMimic-K1-Rev2-Dance1"
CKPT = next(Path("logs/rsl_rl/cyclo_beyondmimic_k1_rev2_dance1").glob("*_dance1_s42_n2048")) / "model_29999.pt"
NUM_ENVS, EVAL_SEED, DEV = 1024, 0, "cuda:0"
CONDITIONS = {"clean": (False, 0.0), "noise": (True, 0.0), "noise_push1": (True, 1.0),
              "noise_push2": (True, 2.0), "noise_push3": (True, 3.0), "zero_action": (False, 0.0)}


def run(name):
  noise, scale = CONDITIONS[name]
  cfg = load_env_cfg(TASK, play=True)
  cfg.seed, cfg.scene.num_envs = EVAL_SEED, NUM_ENVS
  cfg.commands["reference_trajectory"].debug_vis = False
  cfg.observations["actor"].enable_corruption = noise
  if scale > 0:
    push = copy.deepcopy(load_env_cfg(TASK, play=False).events["push_robot"])
    push.params["velocity_range"] = {k: (a * scale, b * scale) for k, (a, b) in push.params["velocity_range"].items()}
    cfg.events["push_robot"] = push
  env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
  term = env.command_manager.get_term("reference_trajectory")
  agent = load_rl_cfg(TASK)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent), device=DEV)
  runner.load(str(CKPT), load_cfg={"actor": True}, strict=True, map_location=DEV)
  policy = runner.get_inference_policy(device=DEV)
  if name == "zero_action":  # control: no policy, joints held at the default pose
    policy = lambda o: torch.zeros(NUM_ENVS, env.action_manager.total_action_dim, device=DEV)
  env.seed(EVAL_SEED)
  obs, _ = venv.reset()
  alive = torch.ones(NUM_ENVS, dtype=torch.bool, device=DEV)
  steps = term.reference.num_frames - 1 - int(term.frame_ids[0])
  sums = {k: 0.0 for k in ("body", "joint_rms", "joint_max")}
  n, fail_t, peak, causes = 0, [], torch.zeros(NUM_ENVS, device=DEV), {}
  with torch.no_grad():
    for s in range(steps):
      # error of the current state against the frame it is supposed to match
      obs, _, _, _ = venv.step(policy(obs))
      bad = env.termination_manager.terminated & alive
      if bad.any():
        fail_t += [round((s + 1) * env.step_dt, 2)] * int(bad.sum())
        for name in env.termination_manager.active_terms:
          c = int((env.termination_manager.get_term(name) & bad).sum())
          if c: causes[name] = causes.get(name, 0) + c
      alive &= ~bad
      m = term.metrics
      a = alive
      dj = m["error_joint_pos"][a] / term.joint_pos.shape[1] ** 0.5
      sums["body"] += float(m["error_body_pos"][a].sum()); sums["joint_rms"] += float(dj.sum())
      peak[a] = torch.maximum(peak[a], m["error_anchor_pos"][a]); n += int(a.sum())
    last = term.metrics["error_anchor_pos"][alive]
  out = {"noise": noise, "push_scale": scale, "envs": NUM_ENVS, "clip_steps": steps, "clip_seconds": steps * env.step_dt,
         "joints": term.joint_pos.shape[1], "final_frame_check": int(term.frame_ids[alive].min()) if alive.any() else None,
         "success_rate": float(alive.float().mean()), "failures": int((~alive).sum()), "failure_causes": causes,
         "failure_time_median_s": sorted(fail_t)[len(fail_t) // 2] if fail_t else None,
         "body_pos_error_m": sums["body"] / max(n, 1), "joint_pos_rms_rad": sums["joint_rms"] / max(n, 1),
         "torso_drift_end_mean_m": float(last.mean()) if len(last) else None, "torso_drift_end_p95_m": float(last.quantile(0.95)) if len(last) else None,
         "torso_drift_peak_mean_m": float(peak[alive].mean()) if alive.any() else None}
  env.close()
  return out


if __name__ == "__main__":
  if len(sys.argv) > 1:  # one condition per process, so GPU memory is released in between
    print("RESULT " + json.dumps(run(sys.argv[1])), flush=True)
  else:
    res = {"checkpoint": CKPT.name, "eval_seed": EVAL_SEED, "conditions": {}}
    for name in CONDITIONS:
      p = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True)
      line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
      if p.returncode or not line:
        sys.exit(f"{name} failed\n{p.stdout[-1000:]}\n{p.stderr[-3000:]}")
      res["conditions"][name] = json.loads(line[0][7:])
      print(name, line[0][7:], flush=True)
    Path("logs/eval/eval_dance.json").write_text(json.dumps(res, indent=1))
