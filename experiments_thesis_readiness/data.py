"""Native NaNs, train-only normalization, persistent seeded damage streams."""
from pathlib import Path
import io,zipfile,urllib.request,hashlib,json
import numpy as np
import pandas as pd
from models import ROOT,correlation_init
from protocol import causal_stream
HERE=Path(__file__).resolve().parent
STATIONS=['Aotizhongxin','Changping','Dongsi','Guanyuan','Shunyi','Wanliu']
COLS=['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
STRIDES={'ETTh1':(2,2,4,64),'AQShunyi':(2,2,4,64),'Weather':(4,4,8,64),'AQBeijing66':(4,4,8,32)}

def build_beijing():
    cache=HERE/'data_cache';cache.mkdir(exist_ok=True)
    dest=cache/'AQBeijing66.csv'
    if dest.exists():return dest
    source=ROOT/'datasets/raw_csv/beijing_air_quality_uci.zip'
    if not source.exists():
        source=cache/'beijing_air_quality_uci.zip'
        if not source.exists():
            urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip',source)
    def csvs(archive):
        for name in archive.namelist():
            if name.lower().endswith('.zip'):
                yield from csvs(zipfile.ZipFile(io.BytesIO(archive.read(name))))
            elif name.lower().endswith('.csv'):yield name,archive.read(name)
    content=list(csvs(zipfile.ZipFile(source)));frames=[];missing={}
    for station in STATIONS:
        matches=[blob for name,blob in content if ('_'+station+'_') in name]
        assert len(matches)==1,(station,len(matches))
        df=pd.read_csv(io.BytesIO(matches[0]))
        stamp=pd.to_datetime(df[['year','month','day','hour']])
        frame=df[COLS].copy();frame.index=stamp;frame.columns=[station+'_'+c for c in COLS]
        assert frame.index.is_unique
        missing[station]=int(frame.isna().sum().sum());frames.append(frame)
    result=pd.concat(frames,axis=1).sort_index()
    assert result.shape==(35064,66),result.shape
    assert int(result.isna().sum().sum())==sum(missing.values())
    assert result.index.equals(pd.date_range('2013-03-01','2017-02-28 23:00:00',freq='h'))
    result.index.name='date';result.to_csv(dest)
    (cache/'AQBeijing66_build.json').write_text(json.dumps(dict(shape=list(result.shape),stations=STATIONS,columns=COLS,missing_by_station=missing,zip_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    return dest

def load_dataset(name,scenario,seed):
    path=build_beijing() if name=='AQBeijing66' else ROOT/'datasets/raw_csv'/('AQShunyi_with_real_NaN.csv' if name=='AQShunyi' else name+'.csv')
    df=pd.read_csv(path);dates=pd.to_datetime(df.pop('date'))
    assert dates.is_monotonic_increasing  # Preserve native duplicate timestamps and original row order.
    raw=df.to_numpy(np.float32);length,n=raw.shape;te=int(.7*length);ve=int(.8*length)
    mean=np.nanmean(raw[:te],0);std=np.maximum(np.nanstd(raw[:te],0),1e-6)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    clean=((raw-mean)/std).astype(np.float32);native=np.isfinite(clean)
    emb,corr=correlation_init(clean[:te],seed)
    rng=np.random.default_rng(seed);blocked=np.zeros_like(native);durations=[]
    if scenario!='C1':
        lo,hi,rate=(48,144,.22) if scenario=='O1' else (96,240,.28)
        online_mean=((lo+hi)/2)*(1-rate)/rate
        for j in range(n):
            pos=0
            while pos<length:
                pos+=int(rng.geometric(1/online_mean))
                if pos>=length:break
                dur=int(rng.integers(lo,hi+1));blocked[pos:min(pos+dur,length),j]=True
                durations.append(dur);pos+=dur
    packet=rng.random(clean.shape)<(.30 if scenario=='C1' else .05)
    mask=native & ~blocked & ~packet
    draw=rng.random(clean.shape);prob=.08 if scenario=='C1' else .02
    obs=np.nan_to_num(clean,nan=0.)+4*((draw<prob/2).astype(np.float32)-(draw>=1-prob/2).astype(np.float32))
    obs[~mask]=0
    streams=causal_stream(obs,mask)
    times=np.arange(length)[:,None];last=np.maximum.accumulate(np.where(mask,times,-1),axis=0)
    return dict(clean=clean,obs=obs,mask=mask,ffill=streams[0],repair=streams[1],eff=streams[2],gap=streams[4],slow_mu=streams[5],slow_scale=streams[6],
        maskgap=(times-last).astype(np.float32),blocked=blocked,embedding=emb,corr=corr,columns=list(df.columns),train_end=te,val_end=ve,
        metadata=dict(dataset=name,scenario=scenario,seed=seed,length=length,channels=n,train_end=te,val_end=ve,strides=STRIDES[name],
            native_nan_count=int((~native).sum()),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            damage_sha256=hashlib.sha256(mask.tobytes()+obs.tobytes()+blocked.tobytes()).hexdigest(),mean=mean.tolist(),std=std.tolist(),correlation=corr.tolist()))
