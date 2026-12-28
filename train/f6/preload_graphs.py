"""Precompute native GPU graphs from existing immutable reader populations.
Uses original _load_set/_get_subdata/normalize_batch; never get_batch, shuffle,
seed, model forward, loss, backward, optimizer or scheduler. All cost is in
startup/100-update warmup, and is reported separately.

f6-adapt adaptation (lead item 4): batch_size>1 readers are prewarmed over the
sampler's consecutive-frame windows (observed strictly consecutive, no wrap,
across 24000 A01/G06 steps). Each window batch is assembled with the native
_get_subdata + normalize_batch and fed to the SAME cache.build the forward uses,
with the forward's exact builder layout coord(bs,nloc,3)/atype(bs,nloc)/box(bs,9).
batch_size==1 behavior is byte-identical to the official module. Sampler state is
never touched (sampler_before/after recorded per system).
"""
from pathlib import Path
import atexit,functools,hashlib,inspect,json,time
import numpy as np,torch
from deepmd.pt_expt.train import training as training
from deepmd.dpmodel.utils.batch import normalize_batch
import graph_preload_cache as cache
RECORD={'systems':[],'fallbacks':[],'artificial_optimizer_updates':0,'sampler_calls':0,'preload_wall_s':0.0}

def unwrap(ds):
    seen=set();todo=[ds]
    while todo:
        x=todo.pop()
        if id(x) in seen:continue
        seen.add(id(x))
        if isinstance(getattr(x,'data_systems',None),list):return x
        for value in getattr(x,'__dict__',{}).values():
            if hasattr(value,'__dict__') and not isinstance(value,(torch.Tensor,torch.nn.Module)):todo.append(value)
    return None

def tensor(value):
    t=torch.from_numpy(value)
    return t.to(training.DEVICE) if np.issubdtype(value.dtype,np.integer) else t.to(dtype=training.GLOBAL_PT_FLOAT_PRECISION,device=training.DEVICE)

def warm_system(model,outer,seen):
    ds=unwrap(outer)
    if ds is None:
        RECORD['fallbacks'].append({'reason':'no native data_systems','type':type(outer).__name__});return
    raw_model=getattr(model,'original_model',model)
    method=getattr(raw_model,'neighbor_graph_method','dense')
    pair=getattr(getattr(raw_model,'atomic_model',None),'pair_excl',None)
    if method!='dense' or (pair is not None and len(pair.get_exclude_types())):
        RECORD['fallbacks'].append({'reason':'unsupported builder/exclusion','method':method});return
    rcut=float(raw_model.get_rcut())
    for index,sub in enumerate(ds.data_systems):
        ident=(id(raw_model),id(sub))
        if ident in seen:continue
        seen.add(ident)
        bs=int(ds.batch_size[index])
        if getattr(sub,'modifier',None) is not None or not hasattr(sub,'_load_set') or not hasattr(sub,'_get_subdata'):
            RECORD['fallbacks'].append({'reason':'modified/non-native reader','type':type(sub).__name__});continue
        if bs<1:
            RECORD['fallbacks'].append({'reason':'non-positive batch','type':type(sub).__name__});continue
        before={k:getattr(sub,k,None) for k in ('iterator','set_count')};start=time.perf_counter();frames=0;misses=cache.COUNTS['misses']
        source=Path(inspect.getfile(type(sub)))
        directories=list(sub.dirs)
        populations=[sub.batch_set] if len(directories)==1 and hasattr(sub,'batch_set') else [sub._load_set(p) for p in directories]
        with torch.no_grad():
            for population in populations:
                geometry={k:population[k] for k in ('coord','type','box') if k in population}
                nframes=int(geometry['coord'].shape[0])
                if bs==1:
                    # official per-frame path (unchanged)
                    for frame_index in range(nframes):
                        batch=sub._get_subdata(geometry,np.array([frame_index],dtype=np.int64))
                        batch=normalize_batch(batch)
                        coord=tensor(batch['coord']).reshape(1,-1,3)
                        atype=tensor(batch['atype']).reshape(1,-1)
                        box=tensor(batch['box']).reshape(1,9) if getattr(sub,'pbc',True) and batch.get('box') is not None else None
                        cache.build(method,coord,atype,box,rcut,pair);frames+=1
                else:
                    # f6-adapt: consecutive-window prewarm (sampler observed
                    # strictly consecutive, no wrap). Same native reader path;
                    # forward builder layout coord(bs,nloc,3)/atype(bs,nloc)/box(bs,9).
                    for start_index in range(nframes-bs+1):
                        batch=sub._get_subdata(geometry,np.arange(start_index,start_index+bs,dtype=np.int64))
                        batch=normalize_batch(batch)
                        atype=tensor(batch['atype'])
                        nloc=int(atype.shape[-1])
                        coord=tensor(batch['coord']).reshape(bs,nloc,3)
                        atype=atype.reshape(bs,nloc)
                        box=tensor(batch['box']).reshape(bs,9) if getattr(sub,'pbc',True) and batch.get('box') is not None else None
                        cache.build(method,coord,atype,box,rcut,pair);frames+=1
        elapsed=time.perf_counter()-start;RECORD['preload_wall_s']+=elapsed
        row=dict(reader=str(type(sub)),directories=list(map(str,directories)),frames=frames,batch_size=bs,rcut=rcut,seconds=elapsed,new_graphs=cache.COUNTS['misses']-misses,sampler_before=before,sampler_after={k:getattr(sub,k,None) for k in before},source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        RECORD['systems'].append(row);print('W1_PRELOAD_SYSTEM '+json.dumps(row,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)),flush=True)

data=training.Trainer.get_data
@functools.wraps(data)
def get_data(self,*args,**kwargs):
    out=data(self,*args,**kwargs)
    if getattr(self,'_w1_preload_ready',False):
        seen=self._w1_preloaded
        for name in ('training_data_by_task','validation_data_by_task'):
            for key,ds in getattr(self,name,{}).items():
                if ds is not None:warm_system(self.models[key],ds,seen)
    return out
training.Trainer.get_data=get_data
init=training.Trainer.__init__
@functools.wraps(init)
def initialize(self,*args,**kwargs):
    out=init(self,*args,**kwargs);self._w1_preload_ready=True;self._w1_preloaded=set();return out
training.Trainer.__init__=initialize
@atexit.register
def report():Path('preload-state.json').write_text(json.dumps(RECORD,indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)))