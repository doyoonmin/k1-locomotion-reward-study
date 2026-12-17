"""Deterministic evaluation of trained velocity policies (no retraining, no source edits).

Run inside the container from /workspace/cyclo_mjlab:
  python logs/eval/eval_deterministic.py
"""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

import source.tasks  # noqa: E402,F401  # register Cyclo tasks
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_runner_cls  # noqa: E402
from scripts.reinforcement_learning.cli import load_rl_cfg  # noqa: E402

TASK = "Cyclo-Velocity-Flat-K1-Rev2-v0"
ROOT = PROJECT_ROOT / "logs/rsl_rl/k1_rev2_velocity"
OUT = PROJECT_ROOT / "logs/eval"
RUNS = [
  ("default", 42, "2026-12-16_18-05-49_baseline"),
  ("default", 43, "2026-12-16_18-44-33_A_default_s43"),
  ("default", 44, "2026-12-16_19-22-12_A_default_s44"),
  ("B", 42, "2026-12-16_19-59-30_B_arate-0.02_s42"),
  ("B", 43, "2026-12-16_20-37-04_B_arate-0.02_s43"),
  ("B", 44, "2026-12-16_21-14-35_B_arate-0.02_s44"),
]
# name: (vx m/s, vy m/s, wz rad/s)
COMMANDS = {
  "stop": (0.0, 0.0, 0.0),
  "forward": (0.8, 0.0, 0.0),
  "sideways": (0.0, 0.4, 0.0),
  "turn": (0.0, 0.0, 0.8),
}
ENVS_PER_CMD = 256
EVAL_SEED = 0
STEPS = 1000  # 20 s at 50 Hz
WARMUP = 100  # first 2 s excluded from tracking/smoothness metrics (falls counted from step 0)


def make_env(device):
  env_cfg = load_env_cfg(TASK, play=True)  # no obs noise, no pushes, no curriculum
  env_cfg.seed = EVAL_SEED
  env_cfg.scene.num_envs = ENVS_PER_CMD * len(COMMANDS)
  c = env_cfg.commands["base_velocity"]
  c.heading_command = False
  c.ranges.heading = None
  c.rel_standing_envs = 0.0
  c.rel_world_envs = 0.0
  c.rel_forward_envs = 0.0
  c.init_velocity_prob = 0.0
  c.resampling_time_range = (1e9, 1e9)
  c.debug_vis = False
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  term = env.command_manager.get_term("base_velocity")
  target = torch.tensor(
    [v for v in COMMANDS.values() for _ in range(ENVS_PER_CMD)], device=device
  )
  orig = term._resample_command

  def resample(env_ids):  # inject fixed commands before observations are computed
    orig(env_ids)
    term.vel_command_b[env_ids] = target[env_ids]

  term._resample_command = resample
  return env, term, target


def state_hash(env):
  robot = env.scene["robot"]
  t = torch.cat([robot.data.root_link_pose_w.flatten(), robot.data.joint_pos.flatten()])
  return hashlib.sha1(t.cpu().numpy().tobytes()).hexdigest()[:12]


def evaluate(env, term, target, run_dir, device):
  agent_cfg = load_rl_cfg(TASK)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=device)
  ckpt = run_dir / "model_2999.pt"
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  env.seed(EVAL_SEED)
  obs, _ = venv.reset()
  init_hash = state_hash(env)
  assert torch.allclose(term.vel_command_b, target), "command injection failed"

  # determinism check: same obs -> same action
  with torch.no_grad():
    a1, a2 = policy(obs), policy(obs)
  deterministic = bool(torch.equal(a1, a2))

  n = env.num_envs
  robot = env.scene["robot"]
  alive = torch.ones(n, dtype=torch.bool, device=device)
  fell_step = torch.full((n,), -1, device=device)
  sums = {k: torch.zeros(n, device=device) for k in ("lin", "yaw", "arate", "jacc")}
  cnt = torch.zeros(n, device=device)
  with torch.no_grad():
    for t in range(STEPS):
      act = policy(obs)
      obs, _, dones, _ = venv.step(act)
      fell = dones.bool() & alive  # episode length is infinite: dones = falls only
      fell_step[fell] = t
      alive &= ~dones.bool()
      if t >= WARMUP:
        m = alive.float()
        lin = torch.norm(target[:, :2] - robot.data.root_link_lin_vel_b[:, :2], dim=-1)
        yaw = torch.abs(target[:, 2] - robot.data.root_link_ang_vel_b[:, 2])
        am = env.action_manager
        arate = torch.sum((am.action - am.prev_action) ** 2, dim=-1)
        jacc = torch.sqrt(torch.mean(robot.data.joint_acc**2, dim=-1))
        for k, v in (("lin", lin), ("yaw", yaw), ("arate", arate), ("jacc", jacc)):
          sums[k] += v * m
        cnt += m

  res = {"checkpoint": str(ckpt.relative_to(PROJECT_ROOT)), "init_state_hash": init_hash,
         "deterministic_action": deterministic, "per_command": {}}
  for i, name in enumerate(COMMANDS):
    sl = slice(i * ENVS_PER_CMD, (i + 1) * ENVS_PER_CMD)
    c = cnt[sl].clamp(min=1)
    ok = cnt[sl] > 0
    res["per_command"][name] = {
      "fall_rate": float((fell_step[sl] >= 0).float().mean()),
      "lin_vel_err_mps": float((sums["lin"][sl] / c)[ok].mean()),
      "yaw_rate_err_radps": float((sums["yaw"][sl] / c)[ok].mean()),
      "action_rate_l2": float((sums["arate"][sl] / c)[ok].mean()),
      "joint_acc_rms_radps2": float((sums["jacc"][sl] / c)[ok].mean()),
    }
  pc = res["per_command"].values()
  res["overall"] = {k: sum(d[k] for d in pc) / len(COMMANDS) for k in next(iter(pc))}

  sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
  s = sd["distribution.std_param"]
  res["policy_std"] = {"mean": float(s.mean()), "min": float(s.min()), "max": float(s.max())}
  return res


def main():
  device = "cuda:0"
  env, term, target = make_env(device)
  out = {"config": {"commands": COMMANDS, "envs_per_command": ENVS_PER_CMD,
                    "eval_seed": EVAL_SEED, "steps": STEPS, "warmup_steps": WARMUP,
                    "step_dt": env.step_dt}, "runs": []}
  for grp, seed, d in RUNS:
    r = evaluate(env, term, target, ROOT / d, device)
    r.update(group=grp, train_seed=seed, run=d)
    print(json.dumps({"run": d, "hash": r["init_state_hash"], "det": r["deterministic_action"],
                      "overall": r["overall"]}), flush=True)
    out["runs"].append(r)
  (OUT / "eval_results.json").write_text(json.dumps(out, indent=1))
  env.close()


if __name__ == "__main__":
  main()
