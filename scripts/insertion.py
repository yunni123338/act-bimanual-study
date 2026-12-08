import csv, os, sys
from pathlib import Path
import numpy as np
import torch
repo=Path(os.environ.get('ACT_REPO', Path.home()/'act')).resolve()
sys.path[:0]=[str(repo),str(repo/'detr')]
import ee_sim_env as ee
import sim_env as sim
from constants import PUPPET_GRIPPER_POSITION_NORMALIZE_FN as grip
from scripted_policy import InsertionPolicy
from policy import ACTPolicy
from utils import sample_insertion_pose
folder=Path(__file__).resolve().parents[1]/'runs'/'insertion'
folder.mkdir(parents=True,exist_ok=True)
data=folder/'data'
data.mkdir(exist_ok=True)
task='sim_insertion_scripted'
sys.argv=['act','--task_name',task,'--ckpt_dir',str(folder),'--policy_class','ACT','--seed','0','--num_epochs','1']
torch.set_num_threads(2)
def ee_obs(self,p):
    return dict(qpos=self.get_qpos(p),env_state=self.get_env_state(p),gripper_ctrl=p.data.ctrl.copy(),
                mocap_pose_left=np.r_[p.data.mocap_pos[0],p.data.mocap_quat[0]],
                mocap_pose_right=np.r_[p.data.mocap_pos[1],p.data.mocap_quat[1]])
ee.InsertionEETask.get_observation=ee_obs
sim.InsertionTask.get_observation=lambda self,p:self.get_qpos(p)
expert=ee.make_ee_sim_env(task)
env=sim.make_sim_env(task)
def poses(seed,n):
    np.random.seed(seed)
    return np.array([np.concatenate(sample_insertion_pose()) for _ in range(n)])
def reset(p):
    sim.BOX_POSE[0]=p.copy()
    return env.reset()
def image():
    return env.physics.render(height=120,width=160,camera_id='top')
def demos(tag,candidates,n):
    path=data/(tag+'.npz')
    if path.exists():
        with np.load(path) as f: return tuple(f[k] for k in ('q','a','im'))
    qs,actions,images,accepted=[],[],[],[]
    for idx,p in enumerate(candidates):
        ee.sample_insertion_pose=lambda:(p[:7],p[7:])
        ts=expert.reset()
        script=InsertionPolicy(False)
        trajectory=[]
        for t in range(400):
            q=ts.observation['qpos'].copy()
            q[[6,13]]=grip(ts.observation['gripper_ctrl'][[0,2]])
            trajectory.append(q)
            ts=expert.step(script(ts))
        ts=reset(p)
        qseq,frames=[],[]
        peak=0
        for t,a in enumerate(trajectory):
            qseq.append(ts.observation)
            if t%5==0: frames.append(image())
            ts=env.step(a)
            peak=max(peak,ts.reward)
        if peak==4:
            qs.append(qseq); actions.append(trajectory); images.append(frames); accepted.append(p)
            print(tag,len(qs),idx+1,flush=True)
        if len(qs)==n: break
    assert len(qs)==n
    np.savez(path,q=qs,a=actions,im=images,p=accepted)
    return tuple(map(np.array,(qs,actions,images)))
cfg=dict(lr=1e-4,lr_backbone=3e-5,num_queries=50,kl_weight=10,hidden_dim=128,dim_feedforward=512,backbone='resnet18',enc_layers=2,dec_layers=3,nheads=4,camera_names=['top'])
def tensor(x): return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def pixels(x): return tensor(np.ascontiguousarray(x)).permute(0,3,1,2).unsqueeze(1)/255
def train(tag,arrays,steps,base=False):
    torch.manual_seed(9)
    rng=np.random.RandomState(9)
    model=ACTPolicy(cfg).cuda()
    path=folder/(tag+'.ckpt')
    if path.exists(): model.load_state_dict(torch.load(path))
    else:
        if not base:
            model.load_state_dict(torch.load(folder/'baseline.ckpt'))
            for group in model.optimizer.param_groups: group['lr']/=3
        q,a,im=arrays
        model.train()
        for step in range(steps):
            e=rng.randint(len(q),size=16); t=rng.randint(80,size=16)*5
            idx=t[:,None]+np.arange(50)
            target=(a[e[:,None],idx.clip(max=399)]-am)/astd
            loss=model(tensor((q[e,t]-qm)/qstd),pixels(im[e,t//5]),tensor(target),torch.as_tensor(idx>=400,device='cuda'))['loss']
            model.optimizer.zero_grad(); loss.backward(); model.optimizer.step()
            if step%500==0: print(tag,step,float(loss),flush=True)
        torch.save(model.state_dict(),path)
    return model.eval()
@torch.inference_mode()
def evaluate(model,tag,positions):
    dest=folder/(tag+'.csv')
    if dest.exists():
        with dest.open() as f: rows=list(csv.DictReader(f))
    else: rows=[]
    with dest.open('a',newline='') as f:
        writer=csv.writer(f)
        if f.tell()==0: writer.writerow(['id','peg_x','peg_y','socket_x','socket_y','peak','return','both_touch','both_lift','parts_touch','insert'])
        for i in range(len(rows),len(positions)):
            p=positions[i]; ts=reset(p); rewards=[]
            for t in range(400):
                if t%10==0:
                    chunk=model(tensor((ts.observation[None]-qm)/qstd),pixels(image()[None]))[0].cpu().numpy()*astd+am
                ts=env.step(chunk[t%10]); rewards.append(int(ts.reward))
            writer.writerow([i,*p[[0,1,7,8]],max(rewards),sum(rewards),*[int(j in rewards) for j in (1,2,3,4)]]); f.flush()
    with dest.open() as f: return list(csv.DictReader(f))
if __name__ == '__main__':
    base=demos('base',poses(100,2000),50)
    qm,am=[v.mean(axis=(0,1)) for v in base[:2]]
    qstd,astd=[v.std(axis=(0,1)).clip(min=.01) for v in base[:2]]
    np.savez(folder/'normalization.npz',qm=qm,am=am,qstd=qstd,astd=astd)
    model=train('baseline',base,5000,True)
    dev=poses(101,50)
    rows=evaluate(model,'development',dev)
    failed=[p for p,r in zip(dev,rows) if int(r['peak'])<4]
    if not failed: failed=list(dev)
    def nearby(seed,n):
        rng=np.random.RandomState(seed); pool=[]
        for _ in range(n):
            p=failed[rng.randint(len(failed))].copy()
            k=[0,1,7,8]; x=p[k]+rng.uniform(-.012,.012,4)
            if np.all(x>=[.1,.4,-.2,.4]) and np.all(x<=[.2,.6,-.1,.6]): p[k]=x;pool.append(p)
        return np.array(pool)
    tests={'random':poses(103,50),'near':nearby(105,200)[:50]}
    for key,p in tests.items(): evaluate(model,'baseline_'+key,p)
    del model
    for tag,candidates in [('A',poses(106,2000)),('B',nearby(107,3000))]:
        extra=demos(tag,candidates,20)
        combined=tuple(np.concatenate((x,y)) for x,y in zip(base,extra))
        model=train(tag,combined,1250)
        for key,p in tests.items(): evaluate(model,tag+'_'+key,p)
        del model,combined,extra
    
