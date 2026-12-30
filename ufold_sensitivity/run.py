from pathlib import Path
project=Path(__file__).resolve().parent
import json,sys,time,torch,numpy as np,base64,zlib
from torch.utils.data import DataLoader
assert torch.cuda.is_available() and 'T4' not in torch.cuda.get_device_name()
sys.path.insert(0,str(project/'code'))
import train_ufold_real as train
from prep_data import to_record
from ufold.data_generator import RNASSDataGenerator
splits=json.loads((project/'splits.json').read_text())
records=json.loads((project/'records.json').read_text())
out=project/'results'
out.mkdir(exist_ok=True)
def loader(ids,shuffle):
    data=[to_record(key,*records[key]) for key in ids]
    gen=RNASSDataGenerator.__new__(RNASSDataGenerator)
    gen.data_x=np.stack([r.seq for r in data])
    gen.data_y=np.stack([r.ss_label for r in data])
    gen.pairs=[r.pairs for r in data]
    gen.seq_length=[r.length for r in data]
    gen.seq_max_len=600
    gen.data_name=ids
    gen.len=len(ids)
    return DataLoader(train.Dataset_FCN(gen),batch_size=1,shuffle=shuffle,num_workers=0)

@torch.no_grad()
def predict(model,ids):
    model.train()
    preds={}
    for key,(_,x,_,length,seq_ori,*_) in zip(ids,loader(ids,False),strict=True):
        logits=model(x.float().cuda())
        res=train.postprocess(logits,seq_ori.float().cuda(),0.01,0.1,100,1.6,True,1.5)
        idx=torch.nonzero(torch.triu(res[0,:length,:length]>.5,1)).cpu().tolist()
        preds[key]=idx
    return preds

def run(family):
    split=splits[family]
    dest=out/family
    dest.mkdir(exist_ok=True)
    if (dest/'predictions.json').exists():
        assert set(json.loads((dest/'predictions.json').read_text()))==set(split['test'])
        return
    torch.manual_seed(0)
    np.random.seed(0)
    model=train.FCNNet(img_ch=17).cuda()
    optim=torch.optim.Adam(model.parameters())
    crit=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([300.],device='cuda'))
    train_dl=loader(split['train'],True)
    valid_dl=loader(split['valid'],False)
    history=[]
    best=-1.
    checkpoint=dest/'last.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
        model.load_state_dict(saved['model'])
        optim.load_state_dict(saved['optimizer'])
        history=saved['history']
        best=saved['best']
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['gpu_rng'])
        print(family,'resuming after epoch',len(history),flush=True)
    for epoch in range(len(history),30):
        start=time.monotonic()
        model.train()
        losses=[]
        for contacts,x,_,length,*_ in train_dl:
            pred=model(x.float().cuda())
            mask=torch.zeros_like(pred)
            mask[:,:length,:length]=1
            loss=crit(pred*mask,contacts.float().cuda())
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        val=train.evaluate(model,valid_dl)
        assert np.isfinite(val) and np.isfinite(losses).all()
        if val>best:
            best=float(val)
            torch.save(model.state_dict(),dest/'best.pt')
        history.append(dict(epoch=epoch,val_f1=float(val),loss=float(np.mean(losses)),seconds=time.monotonic()-start))
        tmp=dest/'last.tmp'
        torch.save(dict(model=model.state_dict(),optimizer=optim.state_dict(),
                        history=history,best=best,cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state()),tmp)
        tmp.replace(checkpoint)
        (dest/'train_log.json').write_text(json.dumps(history))
        print(family,epoch+1,'/30',round(val,4),round(time.monotonic()-start,1),'s',flush=True)
    model.load_state_dict(torch.load(dest/'best.pt',weights_only=True))
    pred=predict(model,split['test'])
    assert set(pred)==set(split['test'])
    tmp=dest/'predictions.tmp'
    tmp.write_text(json.dumps(pred))
    tmp.replace(dest/'predictions.json')
    print('UFOLD_OPTIMAL',family,len(pred),'predictions',flush=True)

def run_all():
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    for f in ['srp','tmRNA','RNaseP','5s','telomerase','tRNA','16s','23s','grp1']:
        run(f)
    assert sum(len(json.loads((out/f/'predictions.json').read_text())) for f in splits)==3865

if __name__=='__main__':
    run_all()
    print('All nine folds complete',flush=True)
