"""Fail closed on the exact replica and DLoop checkpoints."""
import json
from pathlib import Path
from .preflight import sha, TARGET
from .panels import read

def check_int8(root=Path('checkpoints/sglang/qwen3_8b-replica-int8-final'),inputs=Path('acl-inputs')):
    from safetensors import safe_open
    assert sha(root/'config.json')=='7ef324e990997a04ab8b7cbbf6d26df7480b180e63eec65a92d743c8dc82d9a9'
    meta=json.loads((root/'sglang_engine_prepare.json').read_text())
    assert meta['plan']['revision']==TARGET and meta['plan']['scheme']=='W8A16'
    ids=set(meta['calibration_prompt_ids'])
    assert len(ids)==276 and ids.isdisjoint(x['prompt_id'] for x in read(inputs/'standard.jsonl'))
    model=root/'model.safetensors'
    h=sha(model)
    assert h=='1eb43cf0019fe801a14b56c3d604c25042d37078aceaf6119ae6ccc1d2b9f1ec'
    with safe_open(model,framework='pt',device='cpu') as f:
        assert sum(k.startswith('model.layers.') and k.endswith('.weight_packed') for k in f.keys())==252
        assert 'lm_head.weight_packed' in f.keys()
    return h

def check_loop():
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    root=Path('checkpoints/sglang/dloop')
    snapshot_download('naver-ai/DLoop-DFlash-Qwen3-8B', revision='ca6b71dc8a8e1e0cf9ad599f93b67e4fc33dca01',
        local_dir=root,allow_patterns=['config.json','model.safetensors'])
    assert sha(root/'config.json')=='8e28b1268620ae43c829c1203a84432b820d8620d595e588529ab8573d9b6684'
    h=sha(root/'model.safetensors')
    assert h=='11f7656566c6d8c98df759aeb3aef0376c9371facb9f1c05871e880d0443095f'
    with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
        print('DLoop tensors',len(f.keys()),f.keys()[:5],f.keys()[-5:])
    return h

if __name__=='__main__':
    import sys
    variant='loop' if '--loop' in sys.argv else 'int8'
    value=check_loop() if variant=='loop' else check_int8()
    record={'variant':variant,'sha256':value,'code':Path('build.sha256').read_text().strip()}
    Path('runs/'+variant+'.json').write_text(json.dumps(record))
    print('BASELINE VERIFIED',record)
