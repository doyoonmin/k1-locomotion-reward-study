"""Render one 6 s clip of the trained K1 Dance1 policy next to the reference ghost (run from /workspace/cyclo_mjlab)."""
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

TASK = "Cyclo-BeyondMimic-K1-Rev2-Dance1"
CKPT = next(Path("logs/rsl_rl/cyclo_beyondmimic_k1_rev2_dance1").glob("*_dance1_s42_n2048")) / "model_29999.pt"
cfg = load_env_cfg(TASK, play=True)
cfg.seed, cfg.scene.num_envs = 0, 1
c = cfg.commands["reference_trajectory"]
c.debug_vis = True; c.viz.mode = "ghost"; c.viz.ghost_offset = (1.0, 0.5, 0.0)
cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs, cfg.viewer.distance = 1280, 720, 0, 2.3
cfg.viewer.azimuth, cfg.viewer.elevation = 100.0, -8.0
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
agent = load_rl_cfg(TASK)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent), device="cuda:0")
runner.load(str(CKPT), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
env.seed(0)
obs, _ = venv.reset()
term = env.command_manager.get_term("reference_trajectory")
out = Path("logs/eval/videos"); out.mkdir(parents=True, exist_ok=True)
w = imageio.get_writer(out / "dance1.mp4", fps=round(1 / env.step_dt), codec="libx264", quality=8, macro_block_size=1)
bad = n = 0
with torch.no_grad():
  while int(term.frame_ids[0]) < term.reference.num_frames - 1:
    obs, _, d, _ = venv.step(policy(obs)); bad += int(d.sum()); w.append_data(env.render()); n += 1
w.close(); env.close()
print("frames", n, "terminations", bad)
