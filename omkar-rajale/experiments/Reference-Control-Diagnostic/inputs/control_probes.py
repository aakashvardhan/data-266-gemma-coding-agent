"""Import/plugin/source inspection executed inside each verification sandbox."""
DEEP_PROBE = r'''import importlib,importlib.metadata as md,importlib.util,json,os,sys
from pathlib import Path
out={'python':sys.version,'executable':sys.executable,'sys_path':sys.path,'environment':{k:os.environ.get(k) for k in ['PYTHONPATH','PYTEST_ADDOPTS','PYTEST_DISABLE_PLUGIN_AUTOLOAD']},'modules':{},'packages':{},'entry_points':{},'workspace':{}}
for name in ['requests','httpx','rich','pygments','IPython','ipython_pygments_lexers','pytest','pytest_httpbin','httpbin','pytest_asyncio','anyio','fastapi','dirty_equals','inline_snapshot']:
    try:
        m=importlib.import_module(name)
        out['modules'][name]={'ok':True,'file':getattr(m,'__file__',None),'version':getattr(m,'__version__',None)}
        if name=='httpx':out['modules'][name]['has_Stream']=hasattr(m,'Stream')
    except Exception as e:out['modules'][name]={'ok':False,'error':type(e).__name__+': '+str(e)}
for name in ['requests','httpx','rich','pygments','ipython','ipython-pygments-lexers','pytest','pytest-httpbin','httpbin','pytest-asyncio','anyio','starlette','pydantic']:
    try:
        d=md.distribution(name)
        out['packages'][name]={'version':d.version,'location':str(d.locate_file(''))}
    except Exception as e:out['packages'][name]={'error':str(e)}
for group in ['pytest11','pygments.lexers']:
    try:out['entry_points'][group]=[{'name':e.name,'value':e.value,'distribution':getattr(e.dist,'name',None)} for e in md.entry_points(group=group)]
    except Exception as e:out['entry_points'][group]={'error':str(e)}
try:
    from pygments.lexers import get_lexer_for_filename,guess_lexer_for_filename
    a=get_lexer_for_filename('banana.py','import this');b=guess_lexer_for_filename('banana.py','import this')
    out['lexer_probe']={'get_for_filename':{'name':a.name,'aliases':a.aliases,'class_module':type(a).__module__},'guess_for_filename':{'name':b.name,'aliases':b.aliases,'class_module':type(b).__module__}}
except Exception as e:out['lexer_probe']={'error':str(e)}
ws=Path.cwd()
out['workspace']['root']=str(ws)
out['workspace']['src_exists']=(ws/'src').is_dir()
out['workspace']['root_entries']=sorted(p.name for p in ws.iterdir())
for name in ['pyproject.toml','setup.cfg','setup.py','pytest.ini','conftest.py','tests/conftest.py','tests/test_router_include_context.py']:
    p=ws/name
    if p.is_file():out['workspace'][name]=p.read_text(errors='replace')[:18000]
print(json.dumps(out))
'''


def expose_repository_source(manager,sid,package):
    """A diagnostic-only src-layout exposure; writes outside the repository."""
    import json
    from pathlib import Path
    paths=manager.sandboxes[sid]
    workspace=paths['workspace'].resolve();venv=paths['venv'].resolve()
    candidates=[workspace/'src',workspace]
    source=next((p for p in candidates if (p/package/'__init__.py').is_file()),None)
    if source is None:raise RuntimeError(f'No snapshot package found for {package}; do not silently use installed package')
    sites=list(venv.glob('lib/python*/site-packages'))
    assert len(sites)==1
    site=sites[0].resolve();assert site.is_relative_to(venv)
    pth=site/'diagnostic_repository_source.pth'
    pth.write_text('import sys; sys.path.insert(0, '+json.dumps(str(source))+')\n',encoding='utf-8')
    return {'package':package,'workspace':str(workspace),'source_root':str(source),'pth_file':str(pth),
            'note':'Diagnostic-only sandbox import-path correction; no repository/test changes or grading flag changes.'}
