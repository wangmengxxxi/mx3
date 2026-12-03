"""Train three independent offline models per cell; stream three frozen-base TTA arms.

V2: one persistent stream, uniform origins, dual-criterion repair and replay TTA.
"""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans
from core import ROOT, Backbone, Online, descriptor, repair, ffill, SEED, L, H

OUT = Path(__file__).resolve().parent/'runs_v2'
MODELS = ['B0', 'B1', 'S3_Base', 'TTA_Naive_K1', 'TTA_Robust_K1', 'TTA_Cluster_Full']

def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def append(name, row):
    with (OUT/'logs'/name).open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')

def block_outages(length, channels, rng):
    """Semi-Markov: geometric connected spells (mean 192), uniform offline 24..72.

    Mean offline fraction is 48/(192+48)=20%; no future values are consulted.
    """
    blocked=np.zeros((length,channels),dtype=bool); records=[]
    for channel in range(channels):
        pos=0
        if rng.random()<.2:
            residual=int(rng.integers(1,73)); blocked[:residual,channel]=True; pos=residual
        while pos<length:
            pos+=int(rng.geometric(1/192))
            if pos>=length: break
            duration=int(rng.integers(24,73))
            blocked[pos:min(length,pos+duration),channel]=True
            records.append(dict(channel=channel,start=pos,duration=duration,end=min(length,pos+duration)))
            pos+=duration
    return blocked,records

def load(name, scenario, device):
    path = ROOT/'datasets'/'raw_csv'/('AQShunyi_with_real_NaN.csv' if name=='AQShunyi' else name+'.csv')
    df = pd.read_csv(path)
    dates = pd.to_datetime(df.pop('date'))
    assert dates.is_monotonic_increasing and not dates.isna().any()
    raw = df.to_numpy(dtype=np.float32)
    n = len(raw); ve = int(.8*n); te = int(ve*(.875 if name=='Weather' else .75))
    mean = np.nanmean(raw[:te], 0); std = np.nanstd(raw[:te], 0)
    std = np.maximum(std, 1e-6)
    clean = (raw-mean)/std
    native = np.isfinite(clean)
    rng = np.random.default_rng(SEED)
    mask = native.copy(); obs = np.nan_to_num(clean, nan=0.0)
    outage = rng.choice(raw.shape[1], max(1, round(.3*raw.shape[1])), replace=False)
    if scenario=='C1':
        mask &= rng.random(raw.shape) >= .3
        draw = rng.random(raw.shape)
        obs += 4*((draw < .04).astype(np.float32)-(draw >= .96).astype(np.float32))
        corruption=dict(random_missing_rate=float((~mask & native).sum()/native.sum()),spike_probability=.08)
    else:
        blocked,blocks=block_outages(n,raw.shape[1],rng)
        packet=rng.random(raw.shape)<.05
        mask &= ~blocked & ~packet
        draw=rng.random(raw.shape)
        obs+=4*((draw<.01).astype(np.float32)-(draw>=.99).astype(np.float32))
        corruption=dict(block_missing_rate=float(blocked.mean()),random_packet_rate=float(packet.mean()),
                        spike_probability=.02,blocks=len(blocks),min_block=min(r['duration'] for r in blocks),
                        max_block=max(r['duration'] for r in blocks),
                        block_rates_by_channel=blocked.mean(0).tolist(),
                        split_block_rates={key:float(blocked[a:b].mean()) for key,a,b in
                                           [('train',0,te),('validation',te,ve),('test',ve,n)]})
    obs[~mask] = 0
    return dict(clean=torch.tensor(clean, device=device), obs=torch.tensor(obs, device=device),
                mask=torch.tensor(mask, device=device), dates=dates, train_end=te, val_end=ve,
                columns=list(df.columns), corruption=corruption,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), native_missing=int((~native).sum()))

def windows(values, origins, history=True):
    offsets = -torch.arange(L, 0, -1, device=values.device) if history else torch.arange(H, device=values.device)
    return values[origins[:, None]+offsets]

@torch.no_grad()
def prepare(data, origins, batch=128):
    chunks = []
    for ids in origins.split(batch):
        x = windows(data['obs'], ids); m = windows(data['mask'], ids)
        chunks.append(repair(x, m)[0])
    return torch.cat(chunks)

def train(data, dataset, scenario, kind, args):
    seed(); device = data['obs'].device
    te, ve = data['train_end'], data['val_end']
    ids = torch.arange(L, te-H+1, args.train_stride, device=device)
    vi = torch.arange(te, ve-H+1, args.val_stride, device=device)
    # Training/validation arrays are sliced strictly before held-out test boundary.
    assert int(ids.max())+H <= te and int(vi.max())+H <= ve
    def inputs(origins):
        x, m = windows(data['obs'], origins), windows(data['mask'], origins)
        return x if kind=='B0' else ffill(x, m)
    tx = prepare(data, ids) if kind=='S3_Base' else inputs(ids)
    vx = prepare(data, vi) if kind=='S3_Base' else inputs(vi)
    ty, vy = windows(data['clean'], ids, False), windows(data['clean'], vi, False)
    model = Backbone(len(data['columns']), args.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.0005 if dataset=='ETTh1' else .001)
    best = float('inf'); best_epoch = 0; state = None
    for epoch in range(1, args.epochs+1):
        started = time.perf_counter(); model.train(); losses = []
        order = torch.randperm(len(ids), device=device)
        for bi in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            y, feat, pre, penalty = model(tx[bi])
            target = ty[bi]; valid = target.isfinite()
            task = F.l1_loss(y[valid], target[valid])
            align = torch.zeros((), device=device)
            if kind=='S3_Base':
                # Same frozen current-weight teacher in eval mode; no clean test reads.
                model.eval()
                with torch.no_grad():
                    cx = windows(data['clean'], ids[bi]); cm = cx.isfinite()
                    _, cf, cp, _ = model(ffill(cx.nan_to_num(), cm))
                model.train()
                align = F.smooth_l1_loss(feat, cf.detach()) + F.smooth_l1_loss(pre, cp.detach())
            loss = task + penalty + .05*align
            assert torch.isfinite(loss)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step()
            losses.append([task.item(), align.item()])
        model.eval(); err = count = 0
        with torch.no_grad():
            for start in range(0, len(vi), args.batch_size):
                y = model(vx[start:start+args.batch_size])[0]
                target = vy[start:start+args.batch_size]; valid = target.isfinite()
                err += (y[valid]-target[valid]).abs().sum().item(); count += int(valid.sum())
        val = err/count
        if val < best:
            best, best_epoch = val, epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        record = dict(dataset=dataset, scenario=scenario, model=kind, epoch=epoch,
                      train_mae=float(np.mean(losses,0)[0]), alignment=float(np.mean(losses,0)[1]),
                      validation_mae=val, seconds=time.perf_counter()-started,
                      train_windows=len(ids), validation_windows=len(vi), best_epoch=best_epoch)
        append('epochs.jsonl', record)
        print(json.dumps(record), flush=True)
        if epoch-best_epoch >= args.patience: break
    model.load_state_dict(state); model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    torch.save(state, OUT/'cache'/f'{dataset}_{scenario}_{kind}.pt')
    return model

@torch.no_grad()
def prototypes(model, data, args):
    ids = torch.arange(L, data['train_end']-H+1, 32, device=data['obs'].device)
    desc = []
    for batch in ids.split(args.batch_size):
        x, _ = repair(windows(data['obs'], batch), windows(data['mask'], batch))
        _, f, _, _ = model(x)
        period = 24  # fixed 24 sample differences, explicitly not always a day
        desc.append(descriptor(x, f, period).cpu().numpy())
    g = np.concatenate(desc)
    km = KMeans(n_clusters=6, init='k-means++', n_init=10, random_state=SEED).fit(g)
    centers = F.normalize(torch.tensor(km.cluster_centers_, device=data['obs'].device), dim=-1)
    return centers, dict(train_descriptor_windows=len(g), inertia=float(km.inertia_), centers=centers.cpu().tolist())

def evaluate(models, data, dataset, scenario, centers, args):
    n = len(data['columns']); device = data['obs'].device
    frozen = {k:v.detach().clone() for k,v in models['S3_Base'].state_dict().items()}
    global_center = centers[:1]
    # Same adapter initialization for global arms; cluster-specific independently seeded layers.
    seed(); naive = Online(models['S3_Base'], global_center, n, args.width, robust=False, lr=args.tta_lr)
    seed(); robust = Online(models['S3_Base'], global_center, n, args.width, robust=True, lr=args.tta_lr)
    seed(); cluster = Online(models['S3_Base'], centers, n, args.width, robust=True, lr=args.tta_lr)
    online = dict(TTA_Naive_K1=naive, TTA_Robust_K1=robust, TTA_Cluster_Full=cluster)
    stats = {m:np.zeros(3) for m in MODELS}; curve = []; activation = []
    origins = range(data['val_end'], len(data['obs'])-H+1, args.test_stride)
    started = time.perf_counter()
    for step, t in enumerate(origins):
        # Materialize prefix views only; online object never receives clean data.
        obs, mask = data['obs'][:t], data['mask'][:t]
        score = True
        with torch.no_grad():
            x, m = obs[-L:][None], mask[-L:][None]
            repaired, _ = repair(x, m)
            base, feat, _, _ = models['S3_Base'](repaired)
            g = descriptor(repaired, feat); u6 = cluster.cal.route(g)
        predictions = dict(S3_Base=base)
        update_now=(t-data['val_end'])%16==0
        bundle=cluster.feedback(obs,mask,t) if update_now else None
        for name, arm in online.items():
            if update_now: arm.update(obs, mask, t, bundle=bundle)
            u = u6 if name=='TTA_Cluster_Full' else torch.ones(1, 1, device=device)
            with torch.no_grad(): predictions[name] = base + arm.cal(feat.detach(), u)
        date = data['dates'].iloc[t]
        activation.append(dict(dataset=dataset, scenario=scenario, origin=t,
                               date=str(date), hour=date.hour, month=date.month,
                               **{f'cluster_{k}':float(u6[0,k]) for k in range(6)}))
        if score:
            with torch.no_grad():
                predictions['B0'] = models['B0'](x)[0]
                predictions['B1'] = models['B1'](ffill(x,m))[0]
            # The only test-time clean access: scorer, after all updates and predictions.
            target = data['clean'][t:t+H][None]; valid = target.isfinite()
            for name, pred in predictions.items():
                residual = pred[valid]-target[valid]
                se = residual.square().sum().item(); ae = residual.abs().sum().item(); count = residual.numel()
                stats[name] += [se, ae, count]
                curve.append(dict(dataset=dataset, scenario=scenario, model=name, origin=t,
                                  date=str(date), squared_error=se, absolute_error=ae, count=count,
                                  cumulative_mse=stats[name][0]/stats[name][2], window_mse=se/count))
        if step%200==0:
            print(f'STREAM {dataset} {scenario} {step}/{len(origins)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    rows=[]
    for name, (se, ae, count) in stats.items():
        rows.append(dict(dataset=dataset, scenario=scenario, model=name, mse=se/count,
                         mae=ae/count, scored_points=int(count), scored_origins=sum(r['model']==name for r in curve),
                         stream_origins=len(origins), updates=online[name].updates if name in online else 0,
                         update_events=online[name].events if name in online else 0,
                         stream_seconds=time.perf_counter()-started))
    for name, arm in online.items():
        assert all(torch.equal(v, frozen[k]) for k,v in arm.base.state_dict().items())
        assert all(p.grad is None for p in arm.base.parameters())
        for entry in arm.audit:
            assert entry['target_end'] <= entry['t']
        append('audit.jsonl', dict(dataset=dataset, scenario=scenario, model=name, updates=arm.updates,
              feedback_samples=len(arm.audit), max_target_end_minus_t=max(r['target_end']-r['t'] for r in arm.audit),
              update_events=arm.events,partial_samples=sum(r['revealed'] in (16,32) for r in arm.audit),
              valid_points=sum(r['valid'] for r in arm.audit), backbone_has_grad=any(p.grad is not None for p in arm.base.parameters()),
              backbone_bitwise_unchanged=True))
    return rows, curve, activation

def main():
    global OUT
    parser=argparse.ArgumentParser()
    for flag, value in [('epochs',20), ('patience',5), ('width',512), ('batch-size',64),
                        ('train-stride',2), ('val-stride',2), ('test-stride',2)]:
        parser.add_argument('--'+flag, type=int, default=value)
    parser.add_argument('--tta-lr',type=float,default=.001)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    assert args.train_stride==args.val_stride==args.test_stride==2
    OUT=args.output_dir.resolve()
    for directory in ('logs','tables','figures','cache'): (OUT/directory).mkdir(exist_ok=True,parents=True)
    if (OUT/'logs'/'epochs.jsonl').exists():
        raise FileExistsError('Existing epoch log: use a fresh --output-dir; never mix runs')
    gate=json.loads((OUT/'logs'/'causality.json').read_text())
    assert gate['passed'] and gate['max_abs_future_mutation_error']==0.0, 'Run mandatory tests first'
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metadata=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},seed=SEED,torch=torch.__version__, device=str(device),
                  gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                  started_utc=pd.Timestamp.now(tz='UTC').isoformat(), protocol='persistent-block-v2',
                  route_top_k=2,route_temperature=.07,update_every_observations=16,
                  mature_feedback_windows=8,partial_feedback_lengths=[32,16],adam_steps_per_event=2,
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 [Path(__file__),Path(__file__).with_name('core.py')]})
    (OUT/'logs'/'run_config.json').write_text(json.dumps(metadata,indent=2))
    metrics=[]; curves=[]; acts=[]
    for dataset in ('ETTh1','Weather','AQShunyi'):
        for scenario in ('C1','C2'):
            data=load(dataset,scenario,device)
            append('data.jsonl', dict(dataset=dataset,scenario=scenario,
                **{k:v for k,v in data.items() if k not in ('clean','obs','mask','dates')}))
            models={kind:train(data,dataset,scenario,kind,args) for kind in ('B0','B1','S3_Base')}
            centers, info=prototypes(models['S3_Base'],data,args)
            append('prototypes.jsonl',dict(dataset=dataset,scenario=scenario,**info))
            r,c,a=evaluate(models,data,dataset,scenario,centers,args)
            metrics+=r; curves+=c; acts+=a
            pd.DataFrame(metrics).to_csv(OUT/'tables'/'metrics.csv',index=False)
            pd.DataFrame(curves).to_csv(OUT/'tables'/'rolling_errors.csv',index=False)
            pd.DataFrame(acts).to_csv(OUT/'tables'/'activations.csv',index=False)
            print('CELL COMPLETE '+dataset+' '+scenario,flush=True)
    metadata['completed_utc']=pd.Timestamp.now(tz='UTC').isoformat()
    (OUT/'logs'/'run_config.json').write_text(json.dumps(metadata,indent=2))

if __name__=='__main__': main()
