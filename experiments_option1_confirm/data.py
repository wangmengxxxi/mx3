import io,zipfile,hashlib,json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from registry import ROOT,HERE,OUT,digest,write_json
from models import correlation_init
from protocol import causal_stream
STATIONS=['Aotizhongxin','Changping','Dongsi','Guanyuan','Shunyi','Wanliu']
HELDOUT=['Dingling','Gucheng','Huairou','Nongzhanguan','Tiantan','Wanshouxigong']
COLS=['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
STRIDES={'ETTh1':(2,2,4,64),'AQShunyi':(2,2,4,64),'Weather':(4,4,8,64),'AQBeijing66':(4,4,8,32),'AQBeijing_Heldout66':(4,4,8,32)}
def build_beijing(name):
    dest=HERE/'data_cache'/f'{name}.csv'
    if dest.exists():return dest
    source=ROOT/'datasets/raw_csv/beijing_air_quality_uci.zip'
    def csvs(z):
        for entry in z.namelist():
            if entry.lower().endswith('.zip'):yield from csvs(zipfile.ZipFile(io.BytesIO(z.read(entry))))
            elif entry.lower().endswith('.csv'):yield entry,z.read(entry)
    stations=STATIONS if name=='AQBeijing66' else HELDOUT
    blobs=list(csvs(zipfile.ZipFile(source)));frames=[];missing={}
    for station in stations:
        found=[b for p,b in blobs if '_'+station+'_' in p];assert len(found)==1
        df=pd.read_csv(io.BytesIO(found[0]));stamp=pd.to_datetime(df[['year','month','day','hour']])
        frame=df[COLS].copy();frame.index=stamp;assert frame.index.is_unique
        frame.columns=[station+'_'+c for c in COLS];frames.append(frame);missing[station]=int(frame.isna().sum().sum())
    result=pd.concat(frames,axis=1).sort_index();assert result.shape==(35064,66)
    assert result.index.equals(pd.date_range('2013-03-01','2017-02-28 23:00:00',freq='h'))
    assert int(result.isna().sum().sum())==sum(missing.values())
    result.index.name='date';result.to_csv(dest)
    write_json(HERE/'data_cache'/f'{name}_build.json',dict(shape=list(result.shape),stations=stations,columns=COLS,missing=missing,zip_sha256=digest(source)))
    return dest
def normalized(raw,te,seed):
    mean=np.nanmean(raw[:te],0);std=np.maximum(np.nanstd(raw[:te],0),1e-6)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    clean=((raw-mean)/std).astype(np.float32)
    emb,corr=correlation_init(clean[:te],seed)
    return clean,mean,std,emb,corr
def damage(clean,native,scenario,seed,ve):
    n=clean.shape[1]
    rng=np.random.default_rng(seed);blocked=np.zeros_like(native)
    if scenario in ('O1','O2'):
        lo,hi,rate=(48,144,.22) if scenario=='O1' else (96,240,.28)
        online=((lo+hi)/2)*(1-rate)/rate
        for j in range(n):
            pos=0
            while pos<len(clean):
                pos+=int(rng.geometric(1/online))
                if pos>=len(clean):break
                dur=int(rng.integers(lo,hi+1));blocked[pos:min(pos+dur,len(clean)),j]=True;pos+=dur
    if scenario=='RealBlock':
        lo,hi,rate=48,144,.2;online=((lo+hi)/2)*(1-rate)/rate
        for j in range(n):
            pos=ve
            while pos<len(clean):
                pos+=int(rng.geometric(1/online))
                if pos>=len(clean):break
                dur=int(rng.integers(lo,hi+1));blocked[pos:min(pos+dur,len(clean)),j]=True;pos+=dur
        mask=native & ~blocked;obs=np.nan_to_num(clean,nan=0.);obs[~mask]=0
    else:
        packet=rng.random(clean.shape)<(.30 if scenario=='C1' else .05)
        mask=native & ~blocked & ~packet
        draw=rng.random(clean.shape);prob=.08 if scenario=='C1' else .02
        obs=np.nan_to_num(clean,nan=0.)+4*((draw<prob/2).astype(np.float32)-(draw>=1-prob/2).astype(np.float32));obs[~mask]=0
    return obs,mask,blocked

def load_dataset(name,scenario,seed,smoke=False):
    path=build_beijing(name) if name.startswith('AQBeijing') else ROOT/'datasets/raw_csv'/('AQShunyi_with_real_NaN.csv' if name=='AQShunyi' else name+'.csv')
    assert not smoke or name=='AQShunyi'
    df=pd.read_csv(path,nrows=int(.8*35064) if smoke else None)
    dates=pd.to_datetime(df.pop('date'));assert dates.is_monotonic_increasing
    raw=df.to_numpy(np.float32);length=35064 if smoke else len(raw);n=raw.shape[1]
    te=int(.7*length);ve=int(.8*length)
    clean,mean,std,emb,corr=normalized(raw,te,seed);native=np.isfinite(clean)
    obs,mask,blocked=damage(clean,native,scenario,seed,ve)
    streams=causal_stream(obs,mask)
    times=np.arange(len(raw))[:,None];last=np.maximum.accumulate(np.where(mask,times,-1),axis=0)
    return dict(clean=clean,native=native,obs=obs,mask=mask,ffill=streams[0],repair=streams[1],eff=streams[2],gap=streams[4],slow_mu=streams[5],slow_scale=streams[6],
        maskgap=(times-last).astype(np.float32),blocked=blocked,embedding=emb,corr=corr,columns=list(df.columns),train_end=te,val_end=ve,
        metadata=dict(dataset=name,scenario=scenario,seed=seed,shape=list(raw.shape),train_end=te,val_end=ve,strides=STRIDES[name],smoke=smoke,
        mean=mean.tolist(),std=std.tolist(),source_sha256=digest(path),damage_sha256=hashlib.sha256(mask.tobytes()+obs.tobytes()+blocked.tobytes()).hexdigest(),
        native_nan_count=int((~native).sum()),realblock_actual_rate=float((blocked[ve:]&native[ve:]).sum()/max(1,native[ve:].sum())) if scenario=='RealBlock' else None))
def cross_ridge(data):
    te=data['train_end'];n=len(data['columns']);online=data['eff'];x=np.where(online,data['repair'],0).astype(np.float64)
    out=data['repair'].copy();coefs=[];intercepts=[]
    for i in range(n):
        peers=np.arange(n)!=i
        feat=np.concatenate([x[:,peers],(~online[:,peers]).astype(np.float64)],1)
        valid=np.isfinite(data['clean'][:te,i]) & online[:te,i]
        assert valid.sum()>feat.shape[1]
        reg=Ridge(alpha=10.,solver='cholesky').fit(feat[:te][valid],data['clean'][:te,i][valid])
        y=reg.predict(feat);ratio=online[:,peers].mean(1)
        out[:,i]=np.where(online[:,i],out[:,i],ratio*y+(1-ratio)*data['ffill'][:,i])
        coefs.append(reg.coef_);intercepts.append(reg.intercept_)
    return out,dict(alpha=10.,fit_end=te,coefficients=np.array(coefs).tolist(),intercepts=np.array(intercepts).tolist())
