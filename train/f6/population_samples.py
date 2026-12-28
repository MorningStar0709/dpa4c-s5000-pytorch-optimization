"""Cold-only original-reader population representatives, no sampler draw.

f6-adapt adaptation of the official population_samples.py: supports
batch_size>1 (HOF12KA/HOF12K b4) via comma-separated representative frame lists
('CASE/initial/training/train/sid/setid/fid0,fid1,fid2,fid3'); batch_size=1
behavior is byte-identical to the official module. Same _load_set/_get_subdata/
natoms_vec as W3's independently checked inventory; then the exact native
get_data normalization/H2D/drop-optional path. The live reader/RNG are protected
by the caller's cloned-reader cold boundary.
"""
import numpy as np
import torch
from preload_graphs import unwrap

def _from_payload(template):
    """f6-adapt: exact native sampled-batch snapshot (async-pipeline-safe)."""
    import json
    from pathlib import Path
    from deepmd.pt_expt.train import training as T
    p = Path(template['representative_payload'])
    meta = json.loads(p.with_suffix('.json').read_text())
    z = np.load(p)
    def rebuild(prefix, rg, non_tensor):
        out = dict(non_tensor)
        for k in z.files:
            if not k.startswith(prefix):
                continue
            name = k[len(prefix):]
            t = torch.from_numpy(z[k]).to(T.DEVICE)
            if rg.get(name):
                t = t.requires_grad_(True)
            out[name] = t
        return out
    inputs = rebuild('in.', meta.get('rg_in', {}), meta.get('inputs', {}))
    labels = rebuild('lb.', meta.get('rg_lb', {}), meta.get('labels', {}))
    return inputs, labels

def representative(trainer,task,template):
    if template.get('representative_payload'):
        return _from_payload(template)
    parts=template['representative_frame'].split('/')
    assert parts[2:4]==['training','train']
    sid,setid=int(parts[-3]),int(parts[-2])
    fids=[int(x) for x in parts[-1].split(',')]
    outer=trainer.training_data_by_task[task.key];ds=unwrap(outer)
    assert ds is not None
    bs=int(ds.batch_size[sid])
    assert len(fids)==bs,('representative frame count != native batch_size',len(fids),bs)
    sub=ds.data_systems[sid];assert getattr(sub,'modifier',None) is None
    population=sub._load_set(list(sub.dirs)[setid])
    assert all(0<=f<len(population['coord']) for f in fids)
    batch=sub._get_subdata(population,np.array(fids,dtype=np.int64))
    batch['natoms_vec']=ds.natoms_vec[sid]
    prior=outer.__dict__.get('get_batch');had='get_batch' in outer.__dict__
    ready=getattr(trainer,'_w1_preload_ready',None)
    outer.get_batch=lambda *a,**kw:batch
    if ready is not None:trainer._w1_preload_ready=False
    try:return trainer.get_data(is_train=True,task_key=task.key)
    finally:
        if had:outer.get_batch=prior
        else:del outer.get_batch
        if ready is not None:trainer._w1_preload_ready=ready

def sources(trainer,task,plan,selected):
    by_id={x['input_abi_id']:x for x in plan['buckets']}
    for abi in selected:
        yield dict(input_abi_id=abi,source='original immutable native population',frame=by_id[abi]['representative_frame']),*representative(trainer,task,by_id[abi])