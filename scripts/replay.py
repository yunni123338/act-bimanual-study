from insertion import folder, np, torch, train, reset, tensor, pixels, image, env, csv
import cv2, subprocess
s=np.load(folder/'normalization.npz')
qm,qstd,am,astd=[s[k] for k in ('qm','qstd','am','astd')]
labels=['approach','both touched','both lifted','parts touched','inserted']
for idx in [1,5]:
    sides=[]
    for tag in ['baseline','B']:
        model=train(tag,None,0)
        with (folder/(tag+'_near.csv')).open() as f: row=list(csv.DictReader(f))[idx]
        p=np.array([0.,0.,.05,1,0,0,0]*2)
        p[[0,1,7,8]]=[float(row[k]) for k in ['peg_x','peg_y','socket_x','socket_y']]
        ts=reset(p);frames=[]; peak=total=0
        with torch.inference_mode():
            for t in range(400):
                if t%10==0: chunk=model(tensor((ts.observation[None]-qm)/qstd),pixels(image()[None]))[0].cpu().numpy()*astd+am
                ts=env.step(chunk[t%10]); peak=max(peak,int(ts.reward));total+=int(ts.reward)
                if t%2==1:
                    frame=env.physics.render(height=360,width=480,camera_id='angle').copy()
                    cv2.rectangle(frame,(0,0),(480,48),(20,22,25),-1)
                    for y,line in [(19,('Baseline' if tag=='baseline' else 'Fine-tuned B')+f'   |   position {idx}'),(39,f'{(t+1)*.02:.2f}s    Furthest stage: {labels[peak]}')]:
                        cv2.putText(frame,line,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.52,(245,245,245),1,cv2.LINE_AA)
                    frames.append(frame)
        assert (peak,total)==(int(row['peak']),int(row['return'])),(idx,tag,peak,total,row)
        sides.append(frames)
    dest=folder/f'replay_{idx}.mp4'
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x360','-r','25','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    for left,right in zip(*sides): proc.stdin.write(np.concatenate([left,right],axis=1).tobytes())
    proc.stdin.close();assert proc.wait()==0
    print(dest,flush=True)
