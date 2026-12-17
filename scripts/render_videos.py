"""Render A/B walking videos at 1280x720 with the same command sequence (run from /workspace/cyclo_mjlab)."""
import sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import imageio
import torch
import source.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from scripts.reinforcement_learning.cli import load_rl_cfg

TASK = "Cyclo-Velocity-Flat-K1-Rev2-v0"
ROOT = Path("logs/rsl_rl/k1_rev2_velocity")
RUNS = {"A_baseline_s42": "2026-12-16_18-05-49_baseline", "B_arate-0.02_s42": "2026-12-16_19-59-30_B_arate-0.02_s42"}
# (seconds, (vx, vy, wz))
SEQ = [(3, (0.0, 0.0, 0.0)), (4, (0.8, 0.0, 0.0)), (4, (0.0, 0.4, 0.0)), (4, (0.0, 0.0, 0.8))]
SEED = 0

def main(name):
  cfg = load_env_cfg(TASK, play=True)
  cfg.seed = SEED
  cfg.scene.num_envs = 1
  c = cfg.commands["base_velocity"]
  c.heading_command = False; c.ranges.heading = None
  c.rel_standing_envs = c.rel_world_envs = c.rel_forward_envs = c.init_velocity_prob = 0.0
  c.resampling_time_range = (1e9, 1e9)
  cfg.viewer.width, cfg.viewer.height = 1280, 720
  cfg.viewer.max_extra_envs = 0
  cfg.viewer.distance = 3.5
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  term = env.command_manager.get_term("base_velocity")
  cur = torch.tensor([SEQ[0][1]], device="cuda:0")
  orig = term._resample_command
  def resample(ids):
    orig(ids); term.vel_command_b[ids] = cur[ids]
  term._resample_command = resample
  agent_cfg = load_rl_cfg(TASK)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device="cuda:0")
  runner.load(str(ROOT / RUNS[name] / "model_2999.pt"), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  env.seed(SEED)
  obs, _ = venv.reset()
  fps = round(1 / env.step_dt)
  out = Path("logs/eval/videos"); out.mkdir(parents=True, exist_ok=True)
  w = imageio.get_writer(out / f"{name}.mp4", fps=fps, codec="libx264", quality=8, macro_block_size=1)
  falls = 0
  with torch.no_grad():
    for dur, cmd in SEQ:
      cur[0] = torch.tensor(cmd, device="cuda:0"); term.vel_command_b[0] = cur[0]
      for _ in range(int(dur * fps)):
        obs, _, dones, _ = venv.step(policy(obs))
        falls += int(dones.sum())
        w.append_data(env.render())
  w.close(); env.close()
  f = env.render  # noqa
  print(name, "frames", sum(d for d, _ in SEQ) * fps, "falls", falls)

if __name__ == "__main__":
  main(sys.argv[1])
