import ast
import csv
import inspect
import os
import sys
from pathlib import Path

import numpy as np

repo = Path(os.environ.get("ACT_REPO", Path.home() / "act")).resolve()
sys.path.insert(0, str(repo / "detr"))
sys.path.insert(0, str(repo))
import imitate_episodes as act
import sim_env

weights = Path(os.environ["ACT_CKPT_DIR"]).resolve()
out = Path(__file__).resolve().parents[1] / "runs" / "transfer"
out.mkdir(parents=True, exist_ok=True)
task = "sim_transfer_cube_scripted"
sys.argv = [sys.argv[0], "--ckpt_dir", str(weights), "--policy_class", "ACT",
            "--task_name", task, "--seed", "0", "--num_epochs", "2000"]
policy = dict(lr=1e-5, num_queries=100, kl_weight=10, hidden_dim=512,
              dim_feedforward=3200, lr_backbone=1e-5, backbone="resnet18",
              enc_layers=4, dec_layers=7, nheads=8, camera_names=["top"])
config = dict(ckpt_dir=str(weights), state_dim=14, real_robot=False,
              policy_class="ACT", onscreen_render=False, policy_config=policy,
              camera_names=["top"], episode_len=400, task_name=task)

# Use original inference and scoring. Keep only observations consumed by ACT.
def observation(self, physics):
    return {"qpos": self.get_qpos(physics), "images": {}}

sim_env.TransferCubeTask.get_observation = observation
source = inspect.getsource(act.eval_bc)
source = source[:source.index("    # save success rate")] + "    return episode_returns, highest_rewards\n"
start = source.index("                if 'images' in obs:")
end = source.index("                qpos_numpy", start)
source = source[:start] + source[end:]
source = source.replace("curr_image = get_image(ts, camera_names)",
    """if t % query_frequency == 0:
                    obs['images']['top'] = env.physics.render(height=480, width=640, camera_id='top')
                    curr_image = get_image(ts, camera_names)""")
exec(source, act.__dict__)

poses = []
sampler = act.sample_box_pose
pose_file = out / "poses.csv"
if pose_file.exists():
    poses = np.loadtxt(pose_file, delimiter=",", skiprows=1).tolist()
    assert len(poses) == 50

for aggregate in (False, True):
    for label, name in [("best", "policy_best.ckpt"), ("epoch1500", "policy_epoch_1500_seed_0.ckpt"),
                        ("last", "policy_last.ckpt")]:
        group = out / (label + ("_on" if aggregate else "_off"))
        group.mkdir(exist_ok=True)
        result = group / "rollouts.csv"
        if result.exists():
            continue
        store = not poses
        counter = iter(range(50))
        def next_pose():
            idx = next(counter)
            value = sampler()
            if store:
                poses.append(value.tolist())
            return np.array(poses[idx])
        act.sample_box_pose = next_pose
        print("Starting", group.name, flush=True)
        returns, peaks = act.eval_bc(dict(config, temporal_agg=aggregate), name, False)
        assert len(poses) == len(returns) == len(peaks) == 50
        if store:
            np.savetxt(pose_file, poses, delimiter=",", header="x,y,z,qw,qx,qy,qz", comments="")
        tmp = result.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rollout","peak_reward","return","success"])
            w.writerows((i,int(p),int(r),int(p==4)) for i,(p,r) in enumerate(zip(peaks,returns)))
        os.replace(tmp,result)
