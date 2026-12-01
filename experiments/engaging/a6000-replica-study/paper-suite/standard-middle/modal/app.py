from pathlib import Path
import modal
d=Path(__file__).resolve().parent
app=modal.App('ani-item8-l40s-standard')
volume=modal.Volume.from_name('tinyml-experiments',environment_name='main')
image=modal.Image.from_id((d/'runtime-image-id').read_text().strip()) if modal.is_local() else None
if modal.is_local():
    for name in ('source.tar','revision','archive.sha256','expected.json','review.py','run_modal.py'):
        image=image.add_local_file(d/name,'/opt/ani-item8/'+name)
@app.function(image=image,volumes={'/storage':volume},cpu=2,memory=6144,timeout=45*60,serialized=True)
def prepare(weights:bool):
    import sys
    sys.path.insert(0,'/opt/ani-item8')
    from run_modal import preflight
    return preflight(weights)
@app.function(image=image,volumes={'/storage':volume},gpu='L40S',cpu=8,memory=73728,timeout=8*3600,max_containers=1,retries=0,serialized=True)
def sweep():
    import sys
    sys.path.insert(0,'/opt/ani-item8')
    from run_modal import benchmark
    return benchmark()
