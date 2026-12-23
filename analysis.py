# Runner injury classification | injury-labelled running histories
# Attach the original two CSVs or their ZIP. No internet, external models, or prior outputs required.
# Generated archives are research outputs ONLY when SMOKE=False and the verified input
# hashes and cohort checks pass. Never treat indexed row labels as confirmed
# clinical episodes, or these histories as validated prospective forecasts.

import os, sys, io, re, json, zipfile, hashlib, platform, time, shutil, tempfile, warnings
from pathlib import Path
from collections import defaultdict
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pandas as pd
import scipy, sklearn, joblib
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
import lightgbm as lgb
import xgboost as xgb


# ---------- Editable settings ----------
SMOKE = False   # Set True only for a reduced software test.
INPUT = Path(os.environ.get("RUNNER_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("RUNNER_WORK", "/kaggle/working"))
SEED = 34071
THREADS = max(1,min(4,os.cpu_count() or 1))
REPEATS,FOLDS=(1,3) if SMOKE else (5,5)
EPOCHS=2 if SMOKE else 45
BOOT=40 if SMOKE else 2000
DRAWS=4 if SMOKE else 100
MASK_DRAWS=1 if SMOKE else 5
SEEDS=[11,22,33,44,55]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS=1e-7
torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True,warn_only=True)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
warnings.filterwarnings("ignore",message="X does not have valid feature names")
START=time.time()
WORK.mkdir(parents=True,exist_ok=True)
RUN = Path(tempfile.mkdtemp(prefix="runner_injury_smoke_" if SMOKE else "runner_injury_",dir=WORK))
FULL=RUN/"FULL_RESULTS"; SUMMARY=RUN/"SUMMARY_RESULTS"
FULL.mkdir(); SUMMARY.mkdir(); (FULL/"models").mkdir(); (FULL/"folds").mkdir()
print("Runner injury classification |",DEVICE,"|",RUN,flush=True)
def runlog(message):
    with open(FULL/"run_log.txt","a",encoding="utf-8") as f:
        f.write(f"{time.time()-START:.3f}s | {message}\n")
runlog(f"Started; smoke={SMOKE}; device={DEVICE}")
CFG=dict(smoke=SMOKE,seed=SEED,threads=THREADS,repeats=REPEATS,folds=FOLDS,
         seeds=SEEDS,matched_draws=DRAWS,epochs=EPOCHS,bootstrap=BOOT,
         mask_draws=MASK_DRAWS,device=DEVICE,cuda=torch.version.cuda,
         versions={a.__name__:a.__version__ for a in [np,pd,scipy,sklearn,joblib,torch,lgb,xgb,matplotlib]},
         python=platform.python_version(),platform=platform.platform())
def dump(p,value):
    Path(p).write_text(json.dumps(value,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v),allow_nan=False))
def csv(name,rows,where=SUMMARY):
    pd.DataFrame(rows).to_csv(where/(name+".csv"),index=False)
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def capture_source():
    # Normal notebook and scripts; explicit fallback if the execution host disables history.
    candidates=[]
    try:
        ip=get_ipython()
        candidates.append(ip.history_manager.input_hist_raw[-1])
        try: candidates.append(ip.kernel.get_parent().get("content",{}).get("code",""))
        except Exception: pass
    except Exception: pass
    if "__file__" in globals() and Path(__file__).is_file():
        candidates.append(Path(__file__).read_text())
    for s in candidates:
        if isinstance(s,str) and "Runner injury classification" in s and "def run_fold" in s and "PACKAGING VERIFIED" in s:
            return s
    return None
source_code=capture_source()
CFG["source_captured"]=source_code is not None
if source_code is None:
    print("Source capture unavailable in this host; preserve the analysis notebook or Python file.",flush=True)
    (SUMMARY/"SOURCE_CAPTURE_NOTE.txt").write_text("The host did not expose cell source. Retain the analysis notebook or Python script with this run.")
else:
    (SUMMARY/"pipeline.py").write_text(source_code)
EXPECTED_HASHES = {"day":"9c06ecefae9caa4ca831c08c7ebe4d25b0b01e8aa285df526a4e6791c673b6e8",
                   "week":"261ba3a481f3428611cc175eac2b67749ee3d97980d81168af13bd9f932d5a31"}

# ---------- DATA PROVENANCE AND COHORT LOCK ----------
KEYS=["athlete id","date"]
def parse(blob,nrows=None):
    f=pd.read_csv(io.BytesIO(blob),nrows=nrows,encoding="utf-8-sig")
    f.columns=[" ".join(str(c).lower().split()) for c in f]
    if not f.columns.is_unique: raise ValueError("Duplicate column names")
    return f
def candidate_inputs():
    # Prefer named files; permit ZIP versions and identical mirrors, not conflicting versions.
    names={"day_approach_maskedid_timeseries.csv","week_approach_maskedid_timeseries.csv"}
    for p in sorted(INPUT.rglob("*")):
        if p.is_file() and p.suffix.lower()==".csv" and p.name.lower() in names:
            yield str(p),p.read_bytes()
        elif p.is_file() and p.suffix.lower()==".zip":
            with zipfile.ZipFile(p) as z:
                for m in z.infolist():
                    if Path(m.filename).name.lower() in names and "__MACOSX" not in m.filename:
                        yield str(p)+"/"+m.filename,z.read(m)
files={}
for name,blob in candidate_inputs():
    h=parse(blob,0).columns
    if not set(KEYS+["injury"]).issubset(h): raise ValueError("Invalid input schema: "+name)
    kind="day" if "total km.6" in h else "week" if "total kms.2" in h else None
    if kind is None: raise ValueError("Unrecognized input: "+name)
    digest=sha(blob.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n"))
    if kind in files and files[kind][1]!=digest: raise ValueError("Conflicting copies of "+kind)
    files[kind]=(name,digest,parse(blob),sha(blob))
if set(files)!={"day","week"}:
    raise FileNotFoundError("Attach day_approach_maskedID_timeseries.csv and week_approach_maskedID_timeseries.csv")
audit={}
def prepare(kind,T,F,lag):
    name,digest,df,actual=files[kind]
    if not SMOKE and digest!=EXPECTED_HASHES[kind]:
        raise ValueError(f"{kind} SHA256 differs from the verified paired release; check the input files against the published dataset.")
    if df[KEYS].isna().any().any(): raise ValueError("Missing keys")
    df["date"]=pd.to_numeric(df.date,errors="raise")
    df["injury"]=pd.to_numeric(df.injury,errors="raise")
    assert np.isfinite(df.date).all() and (df.date%1==0).all() and set(df.injury.unique())=={0,1}
    df=df.set_index(KEYS,verify_integrity=True).sort_index()
    bases=[c for c in df if all(c+"."+str(i) in df for i in range(1,T))]
    assert len(bases)==F and not any(re.search("injur|date|athlete|label|target",c) for c in bases)
    cols=[[c+("."+str(i) if i else "") for c in bases] for i in range(T)]
    arr=df[sum(cols,[])].to_numpy(dtype=np.float32).reshape(-1,T,F)
    assert np.isfinite(arr).all(), "Original release expected finite values; codes retained"
    lookup=df.index.to_frame(index=False); lookup.date+=lag
    j=df.index.get_indexer(pd.MultiIndex.from_frame(lookup))
    aa,bb=arr[j>=0],arr[j[j>=0]]
    def agree(a,b): return float(np.isclose(a,b,atol=1e-5).mean())
    f,r=agree(aa[:,1:],bb[:,:-1]),agree(aa[:,:-1],bb[:,1:])
    if len(aa)<100 or max(f,r)<.95 or abs(f-r)<.05: raise ValueError(("Ambiguous history order",kind,f,r))
    if r>f: cols=cols[::-1]; arr=arr[:,::-1,:].copy()
    audit[kind]=dict(file=name,sha256=actual,crlf_sha256=digest,rows=len(df),positive=int(df.injury.sum()),
        overlap_pairs=len(aa),lag_days=lag,forward=f,reverse=r,oldest_to_newest=cols,
        excluded=list(df.columns.difference(sum(cols,[]))),negative_counts=dict(zip(bases,(arr<0).sum((0,1)).tolist())))
    return df.injury,arr,bases
yd,xd,dn=prepare("day",7,10,1)
yw,xw,wn=prepare("week",3,22,7)
idx=yd.index.intersection(yw.index).sort_values()
assert yd.loc[idx].equals(yw.loc[idx].astype(yd.dtype)),"Outcome labels disagree"
D=xd[yd.index.get_indexer(idx)]; W=xw[yw.index.get_indexer(idx)]
y=yd.loc[idx].to_numpy(dtype=np.int8); n=len(y)
g,ids=pd.factorize(idx.get_level_values(0)); g=g.astype(np.int16); A=len(ids)
date=idx.get_level_values(1).to_numpy(dtype=np.int32)
relative_day=date-pd.Series(date).groupby(g).transform("min").to_numpy()
assert np.isfinite(D).all() and np.isfinite(W).all()
if not SMOKE:
    assert (n,A,int(y.sum()))==(42680,74,575)
    assert np.array_equal(np.asarray(ids,dtype=int),np.arange(A))
kmidx=dn.index("total km"); wkidx=wn.index("total kms")
km=D[:,:,kmidx]; wk=W[:,:,wkidx]
diff=abs(km.sum(1)-wk[:,-1])
assert np.quantile(diff,.95)<.01, "Daily/weekly mileage mismatch"
audit.update(matched=n,athletes=A,positives=int(y.sum()),prevalence=float(y.mean()),
    daily_only=len(yd)-n,weekly_only=len(yw)-n,daily_only_positive=int(yd.sum()-y.sum()),
    weekly_only_positive=int(yw.sum()-y.sum()),mileage_difference_quantiles=np.quantile(diff,[0,.5,.95,1]).tolist(),
    timing="Relative lag order and cross-resolution mileage only. Label cutoff and confirmed episode boundaries unverified.")
events={}
for gap in [0,7,14,28]:
    v=np.zeros(n,bool)
    for a in range(A):
        j=np.flatnonzero((g==a)&(y==1))
        if len(j): v[j[np.r_[True,np.diff(date[j])>gap]]]=True
    events[gap]=v
audit["proxy_start_counts"]={str(k):int(v.sum()) for k,v in events.items()}
dump(SUMMARY/"input_audit.json",audit)
csv("athletes",[dict(group=a,rows=int((g==a).sum()),positives=int(y[g==a].sum()),
                    gaps=int((np.diff(date[g==a])>1).sum())) for a in range(A)])
csv("id_key",pd.DataFrame({"group":range(A),"source_id":ids}),FULL)
print("Cohort:",n,"rows;",A,"athletes;",int(y.sum()),"positive labels",flush=True)
runlog(f"Cohort {n} rows, {A} athletes, {int(y.sum())} positive indexed labels; input validated")
# Separate daily-only cohort uses the same athlete partitions.
daily_x=xd.reshape(len(yd),-1)
daily_y=yd.to_numpy(dtype=int)
daily_g=pd.Index(ids).get_indexer(yd.index.get_level_values(0))
daily_ix=yd.index.get_indexer(idx)
daily_dates=yd.index.get_level_values(1).to_numpy(dtype=int)
assert (daily_g>=0).all() and np.array_equal(daily_y[daily_ix],y)
del files,xd,xw,yd,yw,idx

# ---------- AUDIT FEATURE DEFINITIONS ----------
recidx=dn.index("perceived recovery"); effidx=dn.index("perceived exertion")
dp=[i for i,c in enumerate(dn) if "perceived" in c]
wp=[i for i,c in enumerate(wn) if any(t in c for t in ("exertion","training success","recovery"))]
def safe_mean(a,axis=1):
    m=np.isfinite(a); return np.divide(np.where(m,a,0).sum(axis),m.sum(axis),
        out=np.full(np.where(m,a,0).sum(axis).shape,np.nan,dtype=float),where=m.sum(axis)>0)
def positive_mean(a):
    return safe_mean(np.where(a>=0,a,np.nan))
def trailing(v):
    return pd.Series(v).groupby(g).transform(lambda a:a.shift().rolling(28,min_periods=5).mean()).to_numpy()
history_full=np.column_stack([trailing(km.sum(1)),trailing(positive_mean(D[:,:,recidx]))])
# Older-history feature set excludes newest daily step AND latest weekly step, including
# their derived aggregates. Its prior reference uses truncated earlier windows only.
history_old=np.column_stack([trailing(km[:,:-1].sum(1)),trailing(positive_mean(D[:,:-1,recidx]))])
ENG_NAMES=["distance_sum","distance_sd","monotony","strain","flat_distance",
           "zero_distance_days","recent_shift","week_change","acute_minus_prior",
           "log_load_ratio","recovery_observed","exertion_observed","negative_recovery_codes",
           "exertion_minus_recovery","observed_exertion_km","prior_load_deviation",
           "prior_recovery_deviation","short_load_history","short_recovery_history",
           "day_missing_fraction","week_missing_fraction"]
def feature_matrix(d,w,rows,variant="standard"):
    old=variant=="older"
    if old: d=d[:,:-1,:]; w=w[:,:-1,:]
    d=d.copy(); w=w.copy()
    # Semantic sensitivity only: not a claim that negative codes are true missingness.
    if variant=="negative_as_missing":
        for j in dp: d[:,:,j]=np.where(d[:,:,j]<0,np.nan,d[:,:,j])
        for j in wp: w[:,:,j]=np.where(w[:,:,j]<0,np.nan,w[:,:,j])
    raw=np.column_stack([d.reshape(len(d),-1),w.reshape(len(w),-1)])
    raw_names=[f"{t}_{j}_{c}" for t,ar,nm in [("day",d,dn),("week",w,wn)] for j in range(ar.shape[1]) for c in nm]
    if variant=="raw": return raw.astype(np.float32),raw_names
    k=d[:,:,kmidx]; wkm=w[:,:,wkidx]; rec=d[:,:,recidx]; eff=d[:,:,effidx]
    count=np.isfinite(k).sum(1); load=np.where(count>0,np.nansum(k,axis=1),np.nan)
    mean=safe_mean(k); sd=np.sqrt(safe_mean((k-mean[:,None])**2))
    mono=np.divide(mean,sd,out=np.zeros(len(k)),where=(sd>1e-5)&np.isfinite(sd))
    mono[~np.isfinite(sd)]=np.nan
    last=wkm[:,-1]; earlier=safe_mean(wkm[:,:-1])
    rr=positive_mean(rec); ee=positive_mean(eff)
    hist=(history_old if old else history_full)[rows]
    hload=np.where(np.isfinite(hist[:,0]),load-hist[:,0],0.)
    hrec=np.where(np.isfinite(hist[:,1]),rr-hist[:,1],0.)
    effortkm=positive_mean(np.where(eff>=0,eff*k,np.nan))
    eng=[load,sd,mono,mono*load,(sd<=1e-5).astype(float),(k==0).sum(1),
         safe_mean(k[:,-3:])-safe_mean(k[:,:-3]),last-wkm[:,-2],last-earlier,
         np.log1p(np.maximum(last,0))-np.log1p(np.maximum(earlier,0)),
         rr,ee,(rec<0).sum(1),ee-rr,effortkm,hload,hrec,
         ~np.isfinite(hist[:,0]),~np.isfinite(hist[:,1]),
         np.isnan(d).mean((1,2)),np.isnan(w).mean((1,2))]
    # Remove all four cross-row inputs unless explicitly running an audit.
    keep=[j for j in range(len(eng)) if variant=="audit" or j not in (15,16,17,18)]
    return np.column_stack([raw,*[eng[j] for j in keep]]).astype(np.float32),raw_names+[ENG_NAMES[j] for j in keep]

def clip(p): return np.clip(np.asarray(p,dtype=float),EPS,1-EPS)
def lg(p): return logit(clip(p))
def nll(t,p): return np.logaddexp(0,lg(p))-t*lg(p)
def ap(t,p): return float(average_precision_score(t,p)) if np.sum(t)>0 else np.nan
def auc(t,p): return float(roc_auc_score(t,p)) if len(np.unique(t))==2 else np.nan
# Repeated grouped partitions. Randomize inside blocks of similar positive counts.
def allocate(groups,k,seed):
    rng=np.random.default_rng(seed)
    size=np.bincount(g);pos=np.bincount(g,weights=y)
    order=sorted(rng.permutation(groups),key=lambda j:-pos[j])
    candidates=[]
    for _ in range(120):
        buckets=[[] for i in range(k)]
        for start in range(0,len(order),k):
            for i,j in zip(rng.permutation(k),order[start:start+k]): buckets[i].append(j)
        counts=np.array([[size[b].sum(),pos[b].sum()] for b in buckets])
        if counts[:,1].min()>0: candidates.append((np.sum((counts.std(0)/counts.mean(0))**2),buckets))
    return min(candidates,key=lambda x:x[0])[1]
splits=[];roles=[]; fold=np.full((REPEATS,n),-1)
for r in range(REPEATS):
    for k,test in enumerate(allocate(np.arange(A),FOLDS,SEED+r)):
        dev=np.setdiff1d(np.arange(A),test)
        inner=allocate(dev,6,SEED+500+100*r+k)
        groups=[sum(inner[2:],[]),inner[0],inner[1],test]
        assert sorted(sum(groups,[]))==list(range(A))
        parts=[np.flatnonzero(np.isin(g,j)) for j in groups]
        for name,j,ix in zip(['fit','early_stop','calibration','test'],groups,parts):
            assert len(np.unique(y[ix]))==2
            roles.append(dict(repeat=r,fold=k,role=name,athletes=len(j),rows=len(ix),positive=int(y[ix].sum()),
                 positive_athletes=len(np.unique(g[ix][y[ix]==1])),prevalence=y[ix].mean(),groups=' '.join(map(str,sorted(j)))))
        assert (fold[r,parts[-1]]==-1).all()
        fold[r,parts[-1]]=k
        splits.append((r,k,*parts))
assert (fold>=0).all()
csv('partitions',roles)
# Keep prior-row diagnostics out of every primary predictor.
within,wnames=feature_matrix(D,W,np.arange(n))
ext,en=feature_matrix(D,W,np.arange(n),'audit')
hist=ext[:,[en.index(c) for c in ENG_NAMES[15:19]]]
assert set(wnames).isdisjoint(ENG_NAMES[15:19])
lag=pd.Series(date).groupby(g).diff().to_numpy()
lead=-pd.Series(date).groupby(g).diff(-1).to_numpy()
startrow=lag!=1
assert (y[startrow].sum()==575 and startrow.sum()==1052)
gapsets=dict(all_rows=np.ones(n,bool),first_or_gap=startrow,after_gap=lag>1,exact_22=lag==22,
             other_gap=(lag>1)&(lag!=22),consecutive=lag==1,isolated_posthoc=startrow&(lead!=1))
csv('timing',[dict(subset=k,rows=j.sum(),positives=y[j].sum(),negative=(1-y[j]).sum(),prevalence=y[j].mean(),
                 rule_AP=ap(y,startrow) if k=='all_rows' else None,rule_AUROC=auc(y,startrow) if k=='all_rows' else None)
              for k,j in gapsets.items()])
csv('gap_distribution',pd.DataFrame({'prior_index_difference':np.nan_to_num(lag,nan=-1),'injury':y}).groupby('prior_index_difference').injury.agg(['size','sum']).reset_index())
# Secondary diagnostics for gap proximity, observedness and short histories.
missing=[];proxies=[]
for kind,T,nm in [('day',D,dn),('week',W,wn)]:
    for label in [0,1]:
        a=T[y==label]
        for j,c in enumerate(nm):
            for step in range(-1,a.shape[1]):
                v=a[:,:,j].flatten() if step<0 else a[:,step,j]
                missing.append(dict(source=kind,feature=c,step=step+1,label=label,cells=len(v),
                  raw_NA=int(np.isnan(v).sum()),negative=int((v<0).sum()),negative_fraction=(v<0).mean(),
                  negative_codes=' '.join(map(str,np.unique(v[v<0]))),zero_fraction=(v==0).mean(),
                  missing_fraction=((v<0)|~np.isfinite(v)).mean()))
for key,t in gapsets.items():
    for label in [0,1]:
        ix=t&(y==label)
        if ix.any():proxies.append(dict(subset=key,label=label,rows=ix.sum(),zero_distance_days=(km[ix]==0).sum(1).mean(),
            zero_session_days=(D[ix,:,dn.index('nr. sessions')]==0).sum(1).mean(),negative_daily_fraction=(D[ix]<0).mean()))
csv('missingness_by_label',missing);csv('rest_by_label_gap',proxies)

# ---------- Feature preprocessing ----------
def prep(x,tr):
    v=np.where(x<0,np.nan,x)
    bounds=np.nanpercentile(v[tr],[.5,99.5],axis=(0,1))
    u=np.clip(v,*bounds)
    mu=np.nanmean(u[tr],axis=(0,1));sd=np.maximum(.05,np.nanstd(u[tr],axis=(0,1)))
    st=dict(bounds=bounds,median=np.nanmedian(v[tr],axis=(0,1)),mean=mu,sd=sd)
    arr=np.concatenate([np.nan_to_num((u-mu)/sd),np.isfinite(v)],axis=2).astype('float32')
    assert np.isfinite(arr).all()
    return arr,st
def tab(a,include=True):
    v,m=np.split(a,2,axis=2)
    if include:
        count=m.sum(1)
        low=np.where(count>0,np.where(m>0,v,np.inf).min(1),0)
        high=np.where(count>0,np.where(m>0,v,-np.inf).max(1),0)
        return np.column_stack([a.reshape(n,-1),v.sum(1)/np.maximum(count,1),low,high,v[:,-1]-v[:,0]])
    return np.column_stack([v.reshape(n,-1),v.mean(1),v.min(1),v.max(1),v[:,-1]-v[:,0]])
def calibrate(t,p):
    z=lg(p)
    def obj(ab):
        a,b=ab;eta=a*z+b; e=expit(eta)-t
        return float(np.mean(np.logaddexp(0,eta)-t*eta)+.002*(a-1)**2),np.array([(e*z).mean()+.004*(a-1),e.mean()])
    res=minimize(obj,[1.,logit(t.mean())-z.mean()],jac=True,method='L-BFGS-B',bounds=[(.02,4),(None,None)],options={'gtol':1e-9})
    if not res.success: raise ValueError(res.message)
    return res.x
def apply(p,ab): return clip(expit(ab[0]*lg(p)+ab[1]))

def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=DEVICE)

# ---------- Temporal networks and daily-load fusion ----------
def branch(c):
    return nn.Sequential(nn.Conv1d(c,32,3,padding=1),nn.GELU(),nn.Dropout(.2),
            nn.Conv1d(32,32,3,padding=1),nn.GELU(),nn.Dropout(.2))
class TCN(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        if mode!='weekly': self.d=branch(10 if mode=='no_masks' else 20)
        if mode in ['weekly','fusion']: self.w=branch(44)
        pair=mode not in ['daily','weekly']
        if pair:
            if mode!='fusion':self.load=nn.Sequential(nn.Linear(30 if mode=='no_masks' else 40,64),nn.GELU(),nn.Dropout(.2))
            self.gate=nn.Linear(128,64)
        self.head=nn.Sequential(nn.Linear(192 if pair else 64,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,d,w):
        def enc(net,x):
            h=net(x.transpose(1,2))
            return torch.cat([h.mean(2),h[:,:,-1]],1)
        mode=self.mode
        if mode=='weekly': h=enc(self.w,w)
        else:
            v,m=d.chunk(2,dim=-1)
            h=enc(self.d,v if mode=='no_masks' else d)
            if mode!='daily':
                if mode=='fusion':s=enc(self.w,w)
                else:
                    def avg(a):
                        if mode=='no_masks':return v[:,a].mean(1)
                        return v[:,a].sum(1)/m[:,a].sum(1).clamp_min(1)
                    older=avg(slice(0,3)); recent=avg(slice(3,7) if mode=='all_days' else slice(5,7))
                    items=[recent,older,recent-older]
                    if mode!='no_masks':items.append(m.mean(1))
                    s=self.load(torch.cat(items,1))
                z=self.gate(torch.cat([h,s],1)).sigmoid()
                h=torch.cat([h,s,z*h+(1-z)*s],1)
        return self.head(h).flatten()
@torch.no_grad()
def infer(net,d,w):
    return torch.cat([net(a,b).sigmoid() for a,b in zip(d.split(2048),w.split(2048))]).cpu().numpy().astype(float)
def mask(a,rate,gen,scenario):
    v,m=a.chunk(2,dim=-1)
    if scenario=='recent':
        drop=torch.zeros_like(m,dtype=torch.bool);drop[:,-1]=True
    else:
        shape=v.shape if scenario=='cell' else (len(v),1,v.shape[2])
        drop=torch.rand(shape,generator=gen,device=DEVICE)<rate
    return torch.cat([v.masked_fill(drop,0),m.masked_fill(drop,0)],2)
training=[]
def fitnet(mode,seed,aug,ds,ws,tag,tr,va):
    torch.manual_seed(seed)
    net=TCN(mode).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015)
    pw=min(12,np.sqrt((1-y[tr].mean())/y[tr].mean()))
    criterion=nn.BCEWithLogitsLoss(pos_weight=tensor([pw]))
    dt,wt,t=ds[tr],ws[tr],tensor(y[tr]);dv,wv=ds[va],ws[va]
    gen=torch.Generator(device=DEVICE).manual_seed(seed+800)
    best=-1.;epoch=0
    for ep in range(1,EPOCHS+1):
        net.train()
        for ix in torch.randperm(len(t),device=DEVICE).split(512):
            d=dt[ix]; opt.zero_grad(set_to_none=True)
            if aug:d=mask(d,.1,gen,'cell')
            loss=criterion(net(d,wt[ix]),t[ix]);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        net.eval();score=ap(y[va],infer(net,dv,wv))
        training.append(dict(**tag,mode=mode,seed=seed,masking=aug,epoch=ep,validation_AP=score,weight=pw))
        if score>best+1e-7:
            best=score;epoch=ep;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if ep-epoch>=6:break
    net.load_state_dict(state);training[-1]['selected_epoch']=epoch
    return net.eval()

main='Load_K3'
def tabmodel(name,seed):
    if name=='LR':return LogisticRegression(C=.01,max_iter=1500,random_state=seed)
    if name=='XGB':return xgb.XGBClassifier(n_estimators=12 if SMOKE else 200,max_depth=3,learning_rate=.04,
        tree_method='hist',min_child_weight=5,reg_lambda=8,n_jobs=THREADS,random_state=seed)
    return lgb.LGBMClassifier(n_estimators=12 if SMOKE else 300,num_leaves=11,min_child_samples=120,reg_lambda=10,
        learning_rate=.035,n_jobs=THREADS,verbosity=-1,random_state=seed,deterministic=True,force_col_wise=True)
def matrix():return np.full((REPEATS,n),np.nan)
P=defaultdict(matrix);RAW=defaultdict(matrix);diagnostics=defaultdict(matrix)
member=np.full((REPEATS,5,n),np.nan);reference=matrix()
calibrators=[]; stress=[]; config={}

# ---------- Model fitting and out-of-fold predictions ----------
def run_fold(r,k,tr,va,ca,te):
    tag=dict(repeat=r,fold=k);prefix=f'r{r}_f{k}';dst=FULL/'models'/prefix;dst.mkdir()
    seed=SEED+100*r+k
    ix=np.r_[ca,te];nc=len(ca);reference[r,te]=y[tr].mean()
    d,sd=prep(D,tr);w,sw=prep(W,tr)
    dt,wt=tensor(d),tensor(w)
    maps={};fitted={}
    def reg(name,p,diag=False):
        ab=calibrate(y[ca],p[:nc]);maps[name]=ab
        pred=apply(p[nc:],ab)
        if diag:diagnostics[name][r,te]=pred
        else:P[name][r,te]=pred;RAW[name][r,te]=p[nc:]
        calibrators.append(dict(**tag,model=name,slope=ab[0],intercept=ab[1],slope_at_bound=bool(np.isclose(ab[0],[.02,4]).any())))
    for use in [True,False]:
        X=np.column_stack([tab(d,use),tab(w,use)])
        for algo in ['LR','LGB','XGB']:
            name=algo if use else algo+'_no_masks'
            clf=tabmodel(algo,seed);config[prefix+'_'+name]={k:(str(v) if isinstance(v,float) and not np.isfinite(v) else v) for k,v in clf.get_params().items()}
            fitted[name]=clf.fit(X[tr],y[tr]);reg(name,clf.predict_proba(X[ix])[:,1])
    del X
    # Supplemental diagnostic controls only. Never feed into the main models.
    for name,j in [('D_within',[]),('load_only',[0]),('recovery_only',[1]),('availability_only',[2,3]),
                   ('deviations',[0,1]),('E_history',[0,1,2,3])]:
        X=np.column_stack([within,hist[:,j]])
        clf=tabmodel('LGB',seed).fit(X[tr],y[tr]);fitted[name]=clf
        reg(name,clf.predict_proba(X[ix])[:,1],True)
    del X
    for name,mode,aug,count in [('Daily_TCN','daily',False,1),('Weekly_TCN','weekly',False,1),
          ('Fusion_TCN','fusion',False,1),('No_augmentation','load',False,3),
          ('No_masks','no_masks',True,3),('All_days','all_days',True,3),('Load','load',True,5)]:
        nets=[fitnet(mode,j,aug,dt,wt,tag,tr,va) for j in SEEDS[:count]]
        torch.save(dict(mode=mode,augmentation=aug,seeds=SEEDS[:count],
           state=[{key:v.cpu() for key,v in m.state_dict().items()} for m in nets]),dst/(name+'.pt'))
        p=np.stack([infer(m,dt[ix],wt[ix]) for m in nets])
        if name=='Load':
            member[r][:,te]=p[:,nc:]
            for c in [1,3,5]:reg('Load_K'+str(c),p[:c].mean(0))
            gen=torch.Generator(device=DEVICE).manual_seed(seed+5000)
            for scenario in ['cell','channel','recent']:
                for rate in ([1.] if scenario=='recent' else [.1,.2,.4]):
                    for draw in range(1 if scenario=='recent' else MASK_DRAWS):
                        a=mask(dt[te],rate,gen,scenario)
                        q=apply(np.mean([infer(m,a,wt[te]) for m in nets[:3]],0),maps[main])
                        stress.append(dict(**tag,scenario=scenario,rate=rate,draw=draw,AP=ap(y[te],q),AUROC=auc(y[te],q),
                            delta_AP=ap(y[te],q)-ap(y[te],P[main][r,te])))
        else:
            reg(name,p.mean(0))
            if name=='No_augmentation':reg('No_augmentation_K1',p[0])
    joblib.dump(dict(daily=sd,weekly=sw,estimators=fitted,calibration=maps),dst/'estimators.joblib',compress=3)
    print(prefix,'K3 AP',round(ap(y[te],P[main][r,te]),5),'seconds',round(time.time()-START),flush=True)
with threadpool_limits(limits=THREADS):
    for split in splits: run_fold(*split)
for a in [*P.values(),*RAW.values(),*diagnostics.values(),reference,member]: assert np.isfinite(a).all()
csv('training',training,FULL);csv('calibrators',calibrators);csv('supplement_stress',stress)
csv('selected_epochs',pd.DataFrame(training).dropna(subset=['selected_epoch']))
dump(SUMMARY/'tabular_parameters.json',config)
np.savez_compressed(FULL/'predictions.npz',y=y,g=g,date=date,fold=fold,reference=reference,member=member,
                   **P,**diagnostics,**{'raw_'+k:v for k,v in RAW.items()})

# AUROC and AP from exact score thresholds at positive records, including ties.
def concordance(p,labels,groups):
    pos=p[labels==1]; who=groups[labels==1]
    out=np.zeros((A,A))
    for j in np.unique(groups):
        neg=np.sort(p[(groups==j)&(labels==0)])
        credit=(np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))*.5
        out[:,j]=np.bincount(who,weights=credit,minlength=A)
    return out
def divide(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
def sums(v):return np.bincount(g,weights=v,minlength=A)
def boot_rank(p):
    lv=np.unique(p[y==1])
    def histo(j):
        a=np.zeros((A,len(lv)+1))
        np.add.at(a,(g[j],np.searchsorted(lv,p[j],side='right')),1)
        return a[:,1:]
    hit=histo(y==1);total=histo(np.ones(n,bool));au=concordance(p,y,g)
    ret=[]
    for i in range(0,len(BW),256):
        w=BW[i:i+256]
        h=w@hit;t=w@total
        tp=h[:,::-1].cumsum(1)[:,::-1];den=t[:,::-1].cumsum(1)[:,::-1]
        ret.extend(divide((h*tp/np.maximum(den,1)).sum(1),h.sum(1)))
    return np.array(ret),divide(((BW@au)*BW).sum(1),npos*(nr-npos))
# Exact unpenalized calibration diagnostic fits. Intercept-only fit uses offset logit(p).
def calibration(y0,p):
    z=lg(p);center=z.mean();x=z-center
    if np.ptp(z)<1e-10:return np.full(3,np.nan)
    def score(ab):
        a,b=ab;eta=a+b*x;e=expit(eta)-y0
        return (np.logaddexp(0,eta)-y0*eta).sum(),np.array([e.sum(),e@x])
    a,b=minimize(score,[logit(y0.mean()),1.],jac=True,method='BFGS').x
    c=0.
    for j in range(20):
        q=expit(z+c);step=(q-y0).sum()/max((q*(1-q)).sum(),1e-12)
        c-=np.clip(step,-3,3)
        if abs(step)<1e-10:break
    return np.array([c,a-b*center,b])
def boot_cal(p):
    # Compress only the nonlinear score equations. Exact per-athlete first moments
    # within each small logit interval; validate against direct individual fits.
    z=lg(p);center=z.mean();x=z-center
    bins=np.clip(np.floor((x-x.min())/max(np.ptp(x),1e-10)*512).astype(int),0,511)
    ids=np.unique(bins,return_inverse=True)[1];h=ids.max()+1
    counts=np.zeros((A,h));mom=np.zeros_like(counts)
    np.add.at(counts,(g,ids),1);np.add.at(mom,(g,ids),x)
    u=mom.sum(0)/counts.sum(0)
    target=BW@sums(x*y)
    allfits=[]
    for i in range(0,len(BW),256):
        w=BW[i:i+256];b0=w@counts;b1=w@mom
        hits=npos[i:i+len(w)];m=nr[i:i+len(w)]
        a=logit(hits/m);b=np.ones(len(w));c=np.zeros(len(w))
        for _ in range(20):
            q=expit(a[:,None]+b[:,None]*u)
            v=q*(1-q)
            e=(b0*q).sum(1)-hits
            f=(b1*q).sum(1)-target[i:i+len(w)]
            aa=(b0*v).sum(1);ab=(b1*v).sum(1);bb=(b1*v)@u
            det=np.maximum(aa*bb-ab*ab,1e-16)
            da=(bb*e-ab*f)/det;db=(aa*f-ab*e)/det
            a-=np.clip(da,-3,3);b-=np.clip(db,-5,5)
            q=expit(center+c[:,None]+u)
            dc=((b0*q).sum(1)-hits)/np.maximum((b0*q*(1-q)).sum(1),1e-10)
            c-=np.clip(dc,-3,3)
            dif=np.maximum.reduce([abs(da),abs(db),abs(dc)])
            if dif.max()<1e-7:break
        t=np.column_stack([c,a-b*center,b])
        t[dif>1e-4]=np.nan
        allfits.append(t)
    approx=np.vstack(allfits)
    # Validate and replace first draws, fall back to exact fits if approximation fails.
    for i in range(min(4,len(BW))):
        ix=np.repeat(np.arange(n),BW[i,g].astype(int))
        exact=calibration(y[ix],p[ix]);err=np.max(abs(approx[i]-exact))
        validation.append(dict(model=name,repeat=r,draw=i,max_error=err))
        if not np.isfinite(err) or err>.005:
            for j in range(len(BW)):
                ix=np.repeat(np.arange(n),BW[j,g].astype(int))
                approx[j]=calibration(y[ix],p[ix])
            break
        approx[i]=exact
    return approx.T
def calc(t,p,ref):
    idx=np.argsort(p,kind='stable')
    ece=sum(abs((p[j]-t[j]).sum()) for j in np.array_split(idx,10))/len(t)
    ci,ai,sl=calibration(t,p)
    return dict(AP=ap(t,p),AUROC=auc(t,p),Brier=np.mean((p-t)**2),BSS=1-np.mean((p-t)**2)/np.mean((ref-t)**2),
                NLL=nll(t,p).mean(),ECE=ece,CITL=ci,intercept=ai,slope=sl,OE=t.sum()/p.sum())
def calcboot(p,ref):
    av,au=boot_rank(p);citl,ai,sl=boot_cal(p)
    br=BW@sums((p-y)**2)
    bins=np.column_stack([np.bincount(g[j],weights=p[j]-y[j],minlength=A)
                          for j in np.array_split(np.argsort(p,kind='stable'),10)])
    return dict(AP=av,AUROC=au,Brier=br/nr,BSS=1-br/(BW@sums((ref-y)**2)),
               NLL=(BW@sums(nll(y,p)))/nr,ECE=abs(BW@bins).sum(1)/nr,CITL=citl,
               intercept=ai,slope=sl,OE=npos/(BW@sums(p)))
BW=np.vstack([np.ones(A),np.random.default_rng(SEED+777).multinomial(A,np.full(A,1/A),size=BOOT)])
nr=BW@np.bincount(g);npos=BW@sums(y)
validation=[];foldmetrics=[];pooled=[];intervals=[];boot={};reliability=[]
def interval(label,measure,arr,family='individual',multi=1):
    v=arr[1:];v=v[np.isfinite(v)];alpha=.05/multi
    lo,hi=np.quantile(v,[alpha/2,1-alpha/2]) if len(v) else (np.nan,np.nan)
    intervals.append(dict(contrast=label,measure=measure,family=family,estimate=arr[0],low=lo,high=hi,level=1-alpha,valid=len(v)))
with threadpool_limits(limits=2):
    for name,pred in P.items():
        byrepeat=[]
        for r,p in enumerate(pred):
            ref=reference[r];pt=calc(y,p,ref)
            for stage,score in [('raw',RAW[name][r]),('calibrated',p)]:
                pooled.append(dict(model=name,repeat=r,stage=stage,**calc(y,score,ref)))
                for k in range(FOLDS):
                    j=fold[r]==k
                    foldmetrics.append(dict(model=name,repeat=r,fold=k,stage=stage,**calc(y[j],score[j],ref[j])))
            for b,j in enumerate(np.array_split(np.argsort(p,kind='stable'),10)):
                reliability.append(dict(model=name,repeat=r,bin=b,mean_risk=p[j].mean(),observed=y[j].mean(),positives=y[j].sum(),rows=len(j)))
            z=calcboot(p,ref)
            for key in z:assert np.isclose(z[key][0],pt[key],atol=1e-6),(name,key,z[key][0],pt[key])
            byrepeat.append(z)
        boot[name]={key:np.mean([s[key] for s in byrepeat],axis=0) for key in byrepeat[0]}
        for key,v in boot[name].items(): interval(name,key,v)
        print('Intervals complete',name,flush=True)
for name in P:
    if name==main:continue
    for key in boot[main]:
        v=boot[main][key]-boot[name][key]
        interval(main+' minus '+name,key,v,'paired')
        if key=='AP':interval(main+' minus '+name,key,v,'paired_AP_adjusted',len(P)-1)
csv('fold_metrics',foldmetrics);csv('pooled_per_repeat',pooled);csv('reliability',reliability)
csv('calibration_numerical_check',validation,FULL)
for title,rows,exclude in [('fold_summary',foldmetrics,['fold','repeat']),('repeat_summary',pooled,['repeat'])]:
    df=pd.DataFrame(rows).drop(columns=exclude).groupby(['model','stage']).agg(['mean','std'])
    df.columns=['_'.join(c) for c in df.columns];df.to_csv(SUMMARY/(title+'.csv'))
np.savez_compressed(FULL/'bootstrap.npz',weights=BW,**{name+'_'+k:v for name,q in boot.items() for k,v in q.items()})

# Alert budgets. Random tie-breaker fixed independently of outcomes. Show full tie range.
rng=np.random.default_rng(SEED+888)
alerts=[];dca=[];selection=[];sim=[];assoc=[];auditrows=[];matchedrows=[]
def entropy(p):return -clip(p)*np.log(clip(p))-(1-clip(p))*np.log1p(-clip(p))
for r in range(REPEATS):
    tie=rng.random(n);blocks=[np.flatnonzero(fold[r]==k) for k in range(FOLDS)]
    for name,pred in P.items():
        p=pred[r];rank=np.lexsort((tie,-p))
        for fraction in [.01,.02,.05,.1]:
            count=int(np.ceil(n*fraction));cut=p[rank[count-1]]
            tp=int(y[rank[:count]].sum());fp=count-tp
            tied=p==cut;need=count-(p>cut).sum();forced=y[p>cut].sum()
            alerts.append(dict(repeat=r,model=name,budget=fraction,alerts=count,TP=tp,FP=fp,precision=tp/count,
                 recall=tp/y.sum(),lift=(tp/count)/y.mean(),false_per_athlete=fp/A,threshold=cut,
                 tied=tied.sum(),ties_taken=need,TP_min=forced+max(0,need-(1-y[tied]).sum()),TP_max=forced+min(need,y[tied].sum())))
        for t in [.005,.01,.015,.02,.025,.03,.04,.05,.075,.10]:
            flagged=p>=t;tp=y[flagged].sum();fp=flagged.sum()-tp
            dca.append(dict(repeat=r,model=name,threshold=t,net_benefit=(tp-fp*t/(1-t))/n,none=0,
                            all=y.mean()-(1-y.mean())*t/(1-t)))
    for size in [3,5]:
        p=P['Load_K'+str(size)][r];mem=member[r,:size];mu=mem.mean(0)
        scores=dict(variance=mem.var(0),entropy=entropy(mu),mutual_information=np.maximum(entropy(mu)-entropy(mem).mean(0),0))
        strata=[h for j in blocks for h in np.array_split(j[np.lexsort((tie[j],p[j]))],10)]
        for method,s in scores.items():
            ordered=[j[np.lexsort((tie[j],s[j]))] for j in blocks]
            for k,j in enumerate(blocks):
                assoc.append(dict(repeat=r,fold=k,K=size,selector=method,rho_raw=spearmanr(s[j],mu[j]).statistic,
                               rho_calibrated=spearmanr(s[j],p[j]).statistic,raw_above_half=(mu[j]>.5).sum()))
            for percent in range(50,101,5):
                keep=np.zeros(n,bool)
                for j in ordered:keep[j[:int(np.ceil(len(j)*percent/100))]]=True
                tag=dict(repeat=r,K=size,selector=method,coverage=percent/100)
                counts=[keep[j].sum() for j in strata]
                observed=ap(y[keep],p[keep]);values=[]
                for b in range(DRAWS if percent<100 else 1):
                    ix=np.concatenate([j if m==len(j) else rng.choice(j,m,replace=False) for m,j in zip(counts,strata)])
                    assert len(ix)==keep.sum()
                    v=ap(y[ix],p[ix]);values.append(v)
                    sim.append(dict(**tag,draw=b,AP=v,positive=y[ix].sum()))
                lo,hi=np.quantile(values,[.025,.975])
                selection.append(dict(**tag,kept=keep.sum(),positive_kept=y[keep].sum(),retention=y[keep].sum()/y.sum(),
                      prevalence=y[keep].mean(),AP=observed,random_mean=np.mean(values),random_low=lo,random_high=hi,
                      delta=observed-np.mean(values),exact_low=bool(observed==lo),same_5dp=round(observed,5)==round(lo,5)))
    for name,q in {**diagnostics,main:P[main],'Daily_TCN':P['Daily_TCN'],'LGB':P['LGB']}.items():
        for key,j in gapsets.items():
            auditrows.append(dict(repeat=r,model=name,subset=key,rows=j.sum(),positive=y[j].sum(),
                    AP=ap(y[j],q[r,j]) if np.unique(y[j]).size==2 else np.nan,AUROC=auc(y[j],q[r,j]),NLL=nll(y[j],q[r,j]).mean()))
csv('alerts',alerts);csv('net_benefit',dca);csv('selection',selection);csv('matched_draws',sim,FULL)
csv('uncertainty_association',assoc);csv('selection_diagnostics',auditrows)
# Decompose AUROC on the same positives using disjoint negative groups.
# Pair-weighted same-athlete and same-index-difference concordance where pairs exist.
def conditional_pairs(p,key):
    frame=pd.DataFrame(dict(group=g,lag=np.nan_to_num(lag,nan=-1),row=np.arange(n)))
    unit={'athlete':['group'],'exact_gap':['lag'],'athlete_gap':['group','lag']}[key]
    selected=np.zeros(n,bool);pairs=np.zeros((A,A));hits=np.zeros((A,A))
    for j in frame[startrow].groupby(unit).indices.values():
        idx=np.flatnonzero(startrow)[j];a=idx[y[idx]==1];b=idx[y[idx]==0]
        if len(a)*len(b)==0: continue
        selected[idx]=True
        d=p[a,None]-p[b][None,:]
        np.add.at(hits,(g[a,None],g[b][None,:]),(d>0)+.5*(d==0))
        np.add.at(pairs,(g[a,None],g[b][None,:]),np.ones_like(d))
    return hits,pairs,selected
with threadpool_limits(limits=2):
    for subset in ['all_rows','first_or_gap','after_gap','exact_22','versus_consecutive','athlete','exact_gap','athlete_gap']:
        estimates={}
        for name in ['D_within','E_history']:
            hit=np.zeros((A,A))
            for p in diagnostics[name]:
                if subset in ['athlete','exact_gap','athlete_gap']:
                    h,pairs,j=conditional_pairs(p,subset)
                else:
                    j=((y==1)|~startrow) if subset=='versus_consecutive' else gapsets[subset]
                    h=concordance(p[j],y[j],g[j])
                    pairs=np.outer(sums(j*y),sums(j*(1-y)))
                hit+=h/REPEATS
            diag=np.diag(pairs)
            if subset in ['athlete','athlete_gap']:
                # Within-athlete pairs repeat once per sampled athlete copy.
                v=divide(BW@np.diag(hit),BW@diag)
            else:v=divide(((BW@hit)*BW).sum(1),((BW@pairs)*BW).sum(1))
            estimates[name]=v
            matchedrows.append(dict(subset=subset,model=name,pairs=pairs.sum(),athletes=np.unique(g[j]).size,
                   eligible_positives=y[j].sum(),eligible_negatives=(1-y[j]).sum(),AUROC=v[0]))
            interval(name+' | '+subset,'AUROC',v,'exploratory_selection')
        interval('E minus D | '+subset,'AUROC',estimates['E_history']-estimates['D_within'],'exploratory_selection')
csv('pair_support',matchedrows);csv('intervals',intervals)

# Study figures. Store vector and high-resolution copies in the full archive.
figdir=FULL/'figures';figdir.mkdir()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def publish(fig,name):
    fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(figdir/(name+'.png'),dpi=400,bbox_inches='tight')
    fig.savefig(SUMMARY/(name+'.png'),dpi=135,bbox_inches='tight')
    plt.close(fig)
def cards(name,title,rows):
    fig,ax=plt.subplots(figsize=(10,.86*len(rows)+1.2))
    ax.set(xlim=(0,10),ylim=(0,len(rows)+1));ax.axis('off')
    ax.text(.05,len(rows)+.57,title,fontsize=15,weight='bold',color='#143044')
    for i,(label,desc) in enumerate(rows):
        yy=len(rows)-i-.05
        ax.add_patch(plt.Rectangle((.05,yy-.39),9.9,.84,color=['#eaf3f3','#f1f3f7'][i%2]))
        ax.text(.24,yy,label,weight='bold',va='center',color='#115861')
        ax.text(2.85,yy,desc,va='center',fontsize=10)
    publish(fig,name)
rr=pd.DataFrame(roles)
lines=[('Source histories',f'{len(daily_y):,} daily rows and {audit["week"]["rows"]:,} weekly rows'),
       ('Paired cohort',f'{n:,} observations from {A} runners including {int(y.sum())} positive labels')]
for role,label in zip(['fit','early_stop','calibration','test'],['Model fitting','Early stopping','Calibration','Held-out test']):
    sub=rr[rr.role==role]
    lines.append((label,f'{sub.athletes.min()}–{sub.athletes.max()} athletes   |   {sub.rows.min():,}–{sub.rows.max():,} rows   |   {sub.positive.min()}–{sub.positive.max()} positive labels'))
lines.append(('Evaluation',f'{REPEATS} repeats × {FOLDS} folds   |   {BOOT:,} athlete bootstrap draws'))
cards('Fig1_design','Athlete-disjoint evaluation',lines)
cards('Fig2_architecture','Daily training history model',[
 ('Input','Seven preceding days × ten variables plus ten observation indicators'),
 ('Temporal branch','Two convolutions with 32 channels and width 3\nMean and final-position pooling yield 64 features'),
 ('Load branch','Recent and earlier means, their difference and availability\n40 inputs map to 64 features'),
 ('Fusion','A learned gate weights each pair of corresponding features'),
 ('Output','The classifier combines both branches with the gated representation'),
 ('Recalibration','Average three probabilities before logistic recalibration\nFit the mapping on separate calibration athletes')])
fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
core=[main,'Daily_TCN','LGB','LR']; colors=['#137772','#bc4b24','#44598f','#8b668a']
for key,color in zip(core,colors):
    for r,p in enumerate(P[key]):
        pr,rec,_=precision_recall_curve(y,p)
        axs[0].plot(rec,pr,color=color,alpha=.6,lw=1,label=key if r==0 else None)
    curve=pd.DataFrame(reliability);q=curve[curve.model==key].groupby('bin').mean(numeric_only=True)
    axs[1].plot(q.mean_risk,q.observed,'.-',color=color)
axs[0].axhline(y.mean(),color='black',ls='--',label='Label prevalence')
axs[0].set(xlabel='Recall',ylabel='Precision (log scale)',yscale='log',title='A   Precision and recall')
lim=max(axs[1].get_xlim()[1],axs[1].get_ylim()[1]);axs[1].plot([0,lim],[0,lim],'k--')
axs[1].set(xlabel='Mean predicted probability',ylabel='Observed fraction',title='B   Calibration by risk decile')
axs[0].legend(fontsize=8,loc='upper right');publish(fig,'Fig3_discrimination')
ad=pd.DataFrame(alerts);dc=pd.DataFrame(dca)
fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
for key,color in zip(core,colors):
    q=ad[ad.model==key].groupby('budget').mean(numeric_only=True)
    for ax,col in zip(axs,['recall','false_per_athlete','precision']):
        ax.plot(100*q.index,q[col],'o-',label=key,color=color)
for ax,label in zip(axs,['A   Positive-label recall','B   False alerts per athlete','C   Precision']):
    ax.set(xlabel='Retrospective budget (%)',title=label,xticks=[1,2,5,10])
axs[2].legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8);publish(fig,'Fig4_alerts')
sel=pd.DataFrame(selection)
fig,axs=plt.subplots(2,3,figsize=(13,7.2),layout='constrained')
for i,size in enumerate([3,5]):
    for ax,method in zip(axs[i],['variance','entropy','mutual_information']):
        v=sel[(sel.K==size)&(sel.selector==method)].groupby('coverage').mean(numeric_only=True)
        ax.plot(v.index,v.AP,'o-',ms=3,color=colors[0],label='Selected')
        ax.plot(v.index,v.random_mean,'--',color=colors[1],label='Risk-matched random')
        ax.set(title=f'{method.replace("_"," ").title()}   |   K = {size}',xlabel='Retained fraction',ylabel='Mean AP')
    axs[i,2].legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8)
publish(fig,'Fig5_selection')
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for name,color in zip(core,colors):
    sub=dc[dc.model==name].groupby('threshold').mean(numeric_only=True)
    axs[0].plot(sub.index,sub.net_benefit,label=name,color=color)
axs[0].plot(sub.index,sub['all'],'k--',label='All');axs[0].axhline(0,color='gray',label='None')
axs[0].set(title='Retrospective net benefit',xlabel='Threshold probability',ylabel='Net benefit per record')
axs[0].legend(fontsize=8)
v=pd.DataFrame(stress);v=v[v.scenario!='recent']
for key,q in v.groupby('scenario'):
    b=q.groupby('rate').delta_AP.agg(['mean','std'])
    axs[1].errorbar(b.index,b['mean'],yerr=b['std'],marker='o',label=key)
axs[1].legend();axs[1].set(xlabel='Fraction masked',ylabel='Change in AP (mean ± SD)',title='Synthetic stress tests')
publish(fig,'FigS1_sensitivity')

# Recompute the principal results from saved out-of-fold probabilities before packaging.
with np.load(FULL/'predictions.npz',allow_pickle=False) as bundle:
    assert np.array_equal(bundle['fold'],fold)
    for key in P:
        for r,q in enumerate(bundle[key]):
            assert np.array_equal(q,P[key][r])
            assert np.isclose(ap(y,q),[v['AP'] for v in pooled if v['model']==key and v['repeat']==r and v['stage']=='calibrated'][0])
assert np.allclose(sel[sel.coverage==1].delta,0,atol=1e-10)
assert all(np.isfinite(v).all() for v in [member,reference])
assert len(splits)==REPEATS*FOLDS
assert all(v['valid']>=int(BOOT*.95) for v in intervals if v['family']=='individual')
CFG.update(study='Runner injury classification',version='1.0',elapsed_seconds=time.time()-START,source_code=bool(source_code),
           outcome='Released event-day label after supplied training histories',observations=n,positives=int(y.sum()),athletes=A,
           positive_athletes=int(np.unique(g[y==1]).size),calibration_checks_max_abs_error=float(np.nanmax([v['max_error'] for v in validation])))
dump(SUMMARY/'configuration.json',CFG)
(SUMMARY/'README.md').write_text('# Runner injury classification\n'+('Reduced software test. Exclude these estimates from scientific reporting.\n' if SMOKE else 'Repeated athlete-disjoint evaluation.\n')+"""
## Interpretation
Data selection is outcome dependent. The source paper (doi 10.1123/ijspp.2020-0518) describes different eligibility windows for healthy and injury-labelled days. Records contain preceding histories. Evaluating the released label is retrospective. The results cannot establish prospective performance on uninterrupted calendar days or verified injury onset. This is exploratory internal validation after prior work on this cohort.

## Design
Repeated fivefold evaluation groups athletes by similar positive counts, randomizes within consecutive groups and uses the lowest combined dispersion in positive and row counts among 120 allocations per seed. The same procedure splits development athletes into six groups, four for fitting and one each for early stopping and recalibration. Intervals are conditional on fixed fitted pipelines. Test scores are never used for early stopping, cutoffs for model selection, or fitting transformations. Prior exploratory work informed the protocol. This is not a new independent test cohort.
Fit-only clipping at percentiles 0.5 and 99.5, SD floor 0.05, normalized zero fill. Negative codes in this release are treated as unavailable for main modeling, a coding assumption that may also capture non-training days. Missingness step 0 pools steps. Positive steps count from oldest. Tabular and neural models share the normalized history and observed indicators. No_masks removes explicit indicators and availability summaries, using zero-filled means. Zero patterns can still convey information. All_days compares days 4–7 with 1–3. The primary windows use days 6–7 and 1–3. Both retain all seven input days.
The daily-load branch uses seeds 11, 22 and 33. Load_K5 adds 44 and 55. Each variant is separately recalibrated. No_augmentation_K1 is the paired one-seed comparison. The no-mask and full-window ablations use three seeds. TCN baselines are single fits. Training and architecture settings include batch size 512, patience six, a 32-unit prediction head, a 64-unit load branch and fixed tabular settings in tabular_parameters.json.

## Reading tables
AP is non-interpolated average precision. repeat_summary averages pooled OOF scores over repeats and fold_summary summarizes individual fold estimates. SD describes variation, not independent replications. BSS uses fitting prevalence per fold. CITL estimates an intercept with a fixed unit logit slope. Joint intercept and slope are unpenalized diagnostic fits. OE is observed divided by expected. ECE uses ten equal-frequency bins with fixed membership for bootstrap inference.
Intervals are percentile bootstrap estimates with one multiplicity per athlete shared over repeats, models and masks. Points use individual observations. Only bootstrap calibration equations use numerical compression across 512 logit intervals. The first draws are checked against direct fits and replaced. A discrepancy above 0.005 triggers individual fits for that model and repeat. Calibration numerical diagnostics are in the full archive. Average AP differences across repeats use Bonferroni adjustment for the ensemble-versus-all family. Other comparisons are descriptive. No resampling of neural fits. Selection diagnostics are exploratory. Matched AUROC includes all eligible positive-negative pairs sharing an athlete, an exact prior-day difference or both. The first row is a separate stratum. Support is reported in pair_support.csv. The versus_consecutive contrast compares all positive labels with consecutive negatives only. Single-class subsets have undefined discrimination.
The D/E and historical-feature diagnostics are separate fixed LightGBM analyses using the same athlete partitions as the main models. Load_only and recovery_only add one deviation to D, availability_only adds both short-history flags, deviations adds both deviations. E adds all four. Earlier references use up to 28 previous observed rows. Timing controls are descriptive only. No first-record, spacing, future-date or cross-row information enters the main predictive pipelines.

## Selection and sensitivity analyses
Global retrospective alert budgets use ceil and a seeded outcome-independent tie breaker. The feasible true positive range at each cutoff is provided. Decision curves are descriptive for the selected sample only. Thresholds have no validated clinical interpretation. All uncertainty measures use uncalibrated member probabilities. Predictive entropy is monotone in risk below 0.5. Variance measures member dispersion and mutual information is the difference of predictive and mean member entropy. Selection AP uses calibrated scores. Controls sample identical counts in every fold by risk decile. The simulated range is a random-control interval, not a population confidence interval. Full coverage is deterministic. Synthetic masks affect cells, whole channels or the newest day. Only the full archive contains model weights, raw predictions, detailed draws, IDs and high-resolution figures. Check permissions before sharing.
""")
print(pd.DataFrame(pooled).query("stage=='calibrated'").groupby('model')[['AP','AUROC','BSS','CITL','slope']].mean().round(6))

# ---------- Archive integrity and export ----------
def manifest(folder):
    files={str(p.relative_to(folder)):dict(sha256=file_sha(p),bytes=p.stat().st_size)
           for p in sorted(folder.rglob("*")) if p.is_file() and p!=folder/"manifest.json"}
    dump(folder/"manifest.json",dict(version="runner_injury",smoke=SMOKE,files=files))
    return files
def archive(folder,name):
    checks=manifest(folder)
    path=RUN/("pending_"+name)
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file(): z.write(p,str(Path(folder.name)/p.relative_to(folder)))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={str(Path(folder.name)/p) for p in checks}|{folder.name+"/manifest.json"}
        for p,v in checks.items():
            h=hashlib.sha256(); size=0
            with z.open(folder.name+"/"+p) as f:
                for block in iter(lambda:f.read(1024*1024),b""): h.update(block); size+=len(block)
            assert h.hexdigest()==v["sha256"] and size==v["bytes"],("Archive mismatch",p)
    target=WORK/(("SMOKE_" if SMOKE else "")+name)
    os.replace(path,target)
    return target
compact=archive(SUMMARY,"SUMMARY_RESULTS.zip")
shutil.copytree(SUMMARY,FULL/"summary")
runlog("Compact archive validated; full manifest and archive packaging next")
full=archive(FULL,"FULL_RESULTS.zip")
assert all(file_sha(p)==file_sha(FULL/"summary"/p.relative_to(SUMMARY)) for p in SUMMARY.rglob("*") if p.is_file())
print("Output folders:",FULL,SUMMARY)
print("\nPACKAGING VERIFIED",flush=True)
if compact.stat().st_size>5*1024**2:
    print("Compact archive exceeds the 5 MiB target; retain scientific content rather than truncating it.",flush=True)
for path in [full,compact]:
    print(f"{path} | {path.stat().st_size/1024**2:.2f} MiB | SHA256 {file_sha(path)}",flush=True)

print("Reduced software test complete." if SMOKE else "Analysis complete.")
