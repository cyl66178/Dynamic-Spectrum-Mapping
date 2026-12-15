"""Select Mitsuba's actual RT backend (independent of PyTorch's CUDA build)."""
from __future__ import annotations
import csv,io,subprocess,sys


def gpu_inventory():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        return [{'index':int(row[0]),'name':row[1].strip(),'total_mib':int(row[2]),'free_mib':int(row[3])}
                for row in csv.reader(io.StringIO(result.stdout))]
    except (OSError,ValueError,subprocess.SubprocessError):return []


def configure_rt_device(request='auto'):
    import mitsuba as mi
    import drjit as dr
    cuda=bool(dr.has_backend(dr.JitBackend.CUDA))
    candidates=[v for v in mi.variants() if v.startswith('cuda_') and v.endswith('mono_polarized')]
    use_cuda=request!='cpu' and cuda and bool(candidates)
    errors=[]
    if use_cuda:
        try:
            mi.set_variant(candidates[0])
            test=mi.Float([1.,2.]);dr.eval(test+1);dr.sync_thread()
        except Exception as exc:
            errors.append(str(exc));use_cuda=False
    if request=='cuda' and not use_cuda:
        raise RuntimeError('CUDA RT requested but no working Mitsuba/Dr.Jit CUDA backend. '+ '; '.join(errors))
    if not use_cuda:
        cpu=[v for v in mi.variants() if v.startswith('llvm_') and v.endswith('mono_polarized')]
        if not cpu:raise RuntimeError('No compatible polarized LLVM RT backend installed')
        mi.set_variant(cpu[0])
    report={'requested':request,'backend':mi.variant(),'cuda_available':cuda,
        'gpus':gpu_inventory(),'fallback_errors':errors,
        'python':sys.version.split()[0],
        'note':'RT uses Mitsuba/Dr.Jit, not torch.cuda; memory target is a safety budget, not a utilization guarantee'}
    print(f"[device] requested={request} actual={mi.variant()} GPUs={report['gpus']}",flush=True)
    return report


def is_memory_error(exc):
    message=str(exc).lower()
    return isinstance(exc,MemoryError) or any(s in message for s in
        ('out of memory','out_of_memory','failed to allocate','bad_alloc','memory allocation failed'))


def release_rt_memory():
    import gc,drjit as dr
    gc.collect()
    dr.sync_thread();dr.flush_malloc_cache()
