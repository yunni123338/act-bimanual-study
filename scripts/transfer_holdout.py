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
source = source.replace("num_rollouts = 50", "num_rollouts = count")
source = source.replace("ts = env.reset()", "ts = env.reset()\n        monitor = Hold(env.physics)")
source = source.replace("rewards.append(ts.reward)", "rewards.append(ts.reward)\n                monitor.step(env.physics)")
source = source.replace("highest_rewards.append(episode_highest_reward)", "highest_rewards.append(episode_highest_reward)\n        record(rollout_id, episode_return, episode_highest_reward, monitor.longest)")
class Hold:
    def __init__(self,p):
        names = [p.model.id2name(i,'geom') or '' for i in range(p.model.ngeom)]
        self.left = {i for i,n in enumerate(names) if n.startswith('vx300s_left/10_')}
        self.right = {i for i,n in enumerate(names) if n.startswith('vx300s_right/')}
        self.box = names.index('red_box')
        self.table = names.index('table')
        assert len(self.left)==2 and self.right
        self.had_right = False
        self.streak = self.longest = 0
    def step(self,p):
        others = set()
        for c in p.data.contact[:p.data.ncon]:
            if c.geom1 == self.box: others.add(c.geom2)
            if c.geom2 == self.box: others.add(c.geom1)
        right = bool(others & self.right)
        self.had_right |= right
        held = self.had_right and not right and bool(others & self.left) and self.table not in others
        self.streak = self.streak+1 if held else 0
        self.longest = max(self.longest,self.streak)

act.Hold = Hold
exec(source,act.__dict__)
old_poses = np.loadtxt(out/'poses.csv', delimiter=',', skiprows=1)
out = out/'holdout100'
out.mkdir(exist_ok=True)
np.random.seed(20261208)
poses = np.array([act.sample_box_pose() for _ in range(100)])
assert len(set(map(tuple,np.vstack((old_poses,poses)))))==150
np.savetxt(out/'poses.csv', poses, delimiter=',', header='x,y,z,qw,qx,qy,qz', comments='')
for label,name in [('original','policy_best.ckpt'),('current','policy_epoch_1500_seed_0.ckpt')]:
    file=out/(label+'.csv')
    rows=list(csv.DictReader(file.open())) if file.exists() else []
    start=len(rows)
    assert [int(r['id']) for r in rows]==list(range(start))
    if start==100: continue
    pose_iter=iter(poses[start:])
    act.sample_box_pose=lambda: next(pose_iter).copy()
    act.count=100-start
    with file.open('a',newline='') as f:
        writer=csv.writer(f)
        if start==0: writer.writerow(['id','return','peak','longest_hold_steps','stable'])
        def record(i,total,peak,streak):
            writer.writerow([start+i,int(total),int(peak),streak,int(streak>=25)])
            f.flush()
        act.record=record
        act.eval_bc(dict(config,temporal_agg=True),name,False)
