"""Run the locked paper suite in the amogus volume. Each attempt uses one physical card."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

import modal

PACKAGE=Path('/opt/ani-item8')
VOLUME=Path('/storage')
MODELS=VOLUME/'checkpoints/sglang/ani-item8-standard-w8-180bf51'
OUTPUT=VOLUME/'runs/ani-item8-standard-20261201'
MANIFEST=VOLUME/'data/manifests/standard_v1.jsonl'
SOURCE_ARCHIVE=PACKAGE/'source.tar'
PAPER_SHA='e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed'
vol=modal.Volume.from_name('tinyml-experiments',environment_name='main')
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(path,obj):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def build_source():
    src=Path('/tmp')/('ani-item8-source-'+uuid.uuid4().hex)
    src.mkdir()
    if digest(SOURCE_ARCHIVE)!=(PACKAGE/'archive.sha256').read_text().strip():
        raise ValueError('Source archive checksum mismatch')
    with tarfile.open(SOURCE_ARCHIVE) as archive:archive.extractall(src,filter='data')
    ck=src/'checkpoints/sglang'
    ck.mkdir(parents=True,exist_ok=True)
    for name,source in [('qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8','nvfp4'),('qwen3_8b-drafter-int4','draft-int4'),('qwen3_8b-drafter-int8','draft-int8')]:
        (ck/name).symlink_to(MODELS/source,target_is_directory=True)
    return src
def configure(src):
    os.chdir(src)
    os.environ['PYTHONPATH']=str(src)+':'+str(src/'sglang_plugin')
    os.environ['HF_HOME']=str(VOLUME/'huggingface')
    os.environ['HF_HUB_OFFLINE']='1'
    hub=src/'offline-hub'
    study=src/'experiments/studies/study.exp2.l40s.toml'
    subprocess.run([sys.executable,'-m','tools.engaging.standard_offline_hub',str(study),str(VOLUME/'huggingface/hub'),str(hub)],check=True)
    os.environ['HF_HUB_CACHE']=str(hub)
    subprocess.run(['uv','pip','install','--system','--offline','--no-build-isolation','--no-deps','-e',str(src/'sglang_plugin')],check=True)
    return study
def runtime():
    result={p:metadata.version(p) for p in ('torch','sglang','compressed-tensors','huggingface-hub','transformers')}
    result['sglang_source']=json.loads(metadata.distribution('sglang').read_text('direct_url.json') or '{}').get('vcs_info',{}).get('commit_id')
    assert result['sglang_source']=='a3f0bff5babfe18d3862e134449cd8fd11fcb84a'
    return result
def preflight(check_weights):
    assert digest(MANIFEST)==PAPER_SHA
    src=build_source()
    study=configure(src)
    assert study.is_file()
    versions=runtime()
    # Ensure the pinned HF snapshots and every indexed model shard resolve offline.
    import tomllib
    conf=tomllib.loads(study.read_text())['models']['qwen3_8b']
    for field,revkey in [('target','revision'),('head','head_revision')]:
        snap=src/'offline-hub'/('models--'+conf[field].replace('/','--'))/'snapshots'/conf[revkey]
        assert (snap/'config.json').is_file()
        index=snap/'model.safetensors.index.json'
        names=set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {'model.safetensors'}
        assert all((snap/name).is_file() for name in names)
    res={'versions':versions,'manifest_sha256':PAPER_SHA,'revision':(PACKAGE/'revision').read_text().strip(),'weights':{}}
    if check_weights:
        expected=json.loads((PACKAGE/'expected.json').read_text())
        assert expected==json.loads((MODELS/'transfer-manifest.json').read_text())
        for name,h in expected['small_files'].items():
            if digest(MODELS/name)!=h:raise ValueError('Metadata mismatch '+name)
        for n,h in expected['weights'].items():
            f=MODELS/n/'model.safetensors'
            if digest(f)!=h:raise ValueError('Checkpoint mismatch '+n)
            res['weights'][n]=h
            print('Verified',n,f.stat().st_size,h,flush=True)
        OUTPUT.mkdir(parents=True,exist_ok=True)
        write_json(OUTPUT/'cpu-preflight.json',res)
        vol.commit()
    print(json.dumps(res),flush=True)
    return res
def benchmark():
    proof=json.loads((OUTPUT/'cpu-preflight.json').read_text())
    expected=json.loads((PACKAGE/'expected.json').read_text())['weights']
    if proof['weights']!=expected or proof['versions']!=runtime() or proof['revision']!=(PACKAGE/'revision').read_text().strip() or digest(MANIFEST)!=PAPER_SHA:
        raise ValueError('CPU preflight does not match this run')
    src=build_source()
    study=configure(src)
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA L40S'
    attempt='modal-'+uuid.uuid4().hex[:16]
    base=OUTPUT/attempt
    base.mkdir()
    shutil.copyfile(MANIFEST,base/'input.jsonl')
    shutil.copyfile(PACKAGE/'revision',base/'source-revision')
    shutil.copyfile(OUTPUT/'cpu-preflight.json',base/'cpu-preflight.json')
    os.environ['TINYML_MODAL_RUN_ID']=attempt
    args=[sys.executable,'-u','-m','tools.engaging.standard_middle','--study',str(study),'--manifest',str(base/'input.jsonl'),'--models',str(MODELS),'--out',str(base/'study')]
    provenance={'attempt':attempt,'provider':'modal','cloud_gpu':torch.cuda.get_device_name(0),'uuid':str(torch.cuda.get_device_properties(0).uuid),'input_id':modal.current_input_id(),'function_call_id':modal.current_function_call_id(),'command':args}
    write_json(base/'platform.json',provenance)
    vol.commit()
    print('One-L40S allocation',json.dumps(provenance),flush=True)
    studyout=base/'study'
    last=None
    with (base/'benchmark.log').open('wb') as log:
        child=subprocess.Popen(args,cwd=src,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                pilot=studyout/'pilot-review.json'
                release=studyout/'pilot-reviewed.sha256'
                if pilot.is_file() and not release.exists():
                    cmd=[sys.executable,str(PACKAGE/'review.py'),str(MODELS),str(studyout),attempt,'yes']
                    result=subprocess.run(cmd,capture_output=True,text=True)
                    (base/'independent-pilot.log').write_text(result.stdout+result.stderr)
                    if result.returncode:
                        raise RuntimeError('Independent pilot review failed: '+result.stderr[-1500:])
                    assert release.read_text().strip()==digest(pilot)
                    write_json(base/'pilot-passed.json',{'attempt':attempt,'uuid':provenance['uuid'],'receipt_sha256':digest(pilot),'replays':{k:v['replay']['exact_match'] for k,v in json.loads(pilot.read_text())['pilot'].items() if 'replay' in v}})
                    vol.commit()
                    print(result.stdout,flush=True)
                production=base/'production-started.json'
                if (studyout/'timed/direct_stock_d0/worker_payload.json').is_file() and not production.exists():
                    assert release.read_text().strip()==digest(pilot)
                    write_json(production,{'attempt':attempt,'uuid':provenance['uuid'],'pilot_sha256':digest(pilot),'first_arm':'direct_stock_d0'})
                    vol.commit()
                    print('Full 464-prompt DFlash baseline started',attempt,flush=True)
                progress=studyout/'progress.json'
                state=(len(list((studyout/'smoke').glob('*/meta.json'))),len(list((studyout/'pilot/timed').glob('*/meta.json'))),len(list((studyout/'pilot/traced').glob('*/meta.json'))),tuple(json.loads(progress.read_text())['completed']) if progress.is_file() else ())
                if state!=last:
                    print('Progress',state,flush=True)
                    if state[-1] or state[0] in {0,4,8,12}:vol.commit()
                    last=state
                time.sleep(3)
            if child.returncode:
                raise RuntimeError('Benchmark exited '+str(child.returncode))
            report=json.loads((studyout/'summary.json').read_text())
            assert len(report['arms'])==12 and sum(v['replay']['exact_match'] for v in report['arms'].values() if 'replay' in v)==3712
            write_json(base/'complete.json',{'attempt':attempt,'sha256':digest(studyout/'summary.json'),'verified_replays':3712})
            print('Full sweep complete',attempt,flush=True)
            return attempt
        except BaseException as e:
            write_json(base/'failure.json',{'exception':str(e)})
            if child.poll() is None:child.terminate()
            raise
        finally:
            log.flush()
            vol.commit()
