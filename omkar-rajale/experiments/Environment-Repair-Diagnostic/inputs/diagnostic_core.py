"""Replay Phase 2 only. No agent, model registry, model server, or inference calls."""
import asyncio
import csv
import hashlib
import importlib.metadata
import inspect
import json
import logging
import re
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')


PROBE = '''import importlib,json,sys,sysconfig
out={'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,'purelib':sysconfig.get_paths()['purelib'],'sys_path':sys.path,'modules':{}}
for name in ['pytest','fastapi','starlette','pydantic','dirty_equals','inline_snapshot','asttokens','executing','rich','pluggy','packaging','typing_extensions']:
    try:
        m=importlib.import_module(name)
        out['modules'][name]={'ok':True,'file':getattr(m,'__file__',None),'version':getattr(m,'__version__',None)}
    except Exception as e:
        out['modules'][name]={'ok':False,'error':type(e).__name__+': '+str(e)}
print(json.dumps(out))
'''


async def run_diagnostic(data_dir, bundle_dir, output_dir):
    # Import the actual public harness; never invoke Evaluator.evaluate_task/Phase 1.
    from swegemma.config import EvalConfig
    from swegemma.models import load_tasks
    from swegemma.sandbox import SubprocessManager
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness import verification
    from swegemma.harness import container_setup

    data_dir, bundle_dir, output_dir = map(Path, (data_dir, bundle_dir, output_dir))
    manifest = json.loads((bundle_dir / 'diagnostic_v2_manifest.json').read_text())
    assert hashlib.sha256((data_dir / 'tasks.jsonl').read_bytes()).hexdigest() == manifest['tasks_sha256'], 'Competition task file changed; review before running.'
    wheel_dir=bundle_dir/'dependency_wheels'
    for filename, expected_hash in manifest['dependency_wheels'].items():
        wheel=wheel_dir/filename
        assert wheel.is_file() and hashlib.sha256(wheel.read_bytes()).hexdigest()==expected_hash, f'Missing or changed wheel: {filename}'
    save(output_dir.parent/'diagnostic_v2_last_wheel_check.json', {'wheel_count':len(manifest['dependency_wheels']),'verified':True})
    assert importlib.metadata.version('swegemma') == '0.2.11', 'This diagnostic targets swegemma 0.2.11; inspect the new API before replay.'
    assert all(k in inspect.signature(verification.verify_task).parameters for k in ['docker','config','task','snapshot_path','agent_patch'])
    output_dir.mkdir(parents=True, exist_ok=False)
    sources = {name: inspect.getsource(module) for name, module in [('verification', verification), ('container_setup', container_setup)]}
    for name, source in sources.items():
        (output_dir / f'installed_{name}.py').write_text(source, encoding='utf-8')
    save(output_dir / 'runtime.json', {
        'python':sys.version, 'executable':sys.executable,
        'packages':{n:importlib.metadata.version(n) for n in ['swegemma','adk-submission','adk-eval-core','google-adk']},
        'source_hashes':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'phase':'verification only', 'model_loaded':False,
        'remediation':'Pinned bundled packages installed in isolated sandbox site-packages; post-install imports checked; no source/test edits.'})
    save(output_dir / 'input_manifest.json', manifest)
    tasks = {t.instance_id:t for t in load_tasks(data_dir / 'tasks.jsonl')}
    original_install = verification.install_test_dependencies
    rows = []
    for mode in ['stock', 'isolated_missing_deps']:
        for tid in manifest['task_ids']:
            for patch_kind in ['saved_agent', 'reference_control']:
                case_dir = output_dir / mode / tid / patch_kind
                case_dir.mkdir(parents=True)
                task = tasks[tid]
                patch_file = bundle_dir / 'saved_patches' / f'{tid}.patch'
                assert hashlib.sha256(patch_file.read_bytes()).hexdigest() == manifest['patch_sha256'][tid]
                patch = patch_file.read_text() if patch_kind == 'saved_agent' else task.patch
                assert patch.strip(), f'Missing {patch_kind} patch for {tid}'
                manager = SubprocessManager(timeout_seconds=120, system_site_packages=True)
                raw_exec = manager.exec
                logs, probes, install_records, collections = [], [], [], []
                fixed_ids = set()
                def exec_logged(sid, command, *, timeout=None):
                    # Capture preparation and grader output. The actual grading command is unchanged.
                    if '-m pytest ' in command and '--collect-only' not in command:
                        p = raw_exec(sid, 'cd /workspace && python3 -s -c ' + shlex.quote(PROBE), timeout=60)
                        probes.append({'exit_code':p.exit_code,'stdout':p.stdout,'stderr':p.stderr})
                        save(case_dir / 'sandbox_imports.json', probes)
                        collect_cmd = re.sub(r'--junitxml=\S+\s*', '', command) + ' --collect-only'
                        c = raw_exec(sid, collect_cmd, timeout=60)
                        collections.append({'command':collect_cmd,'exit_code':c.exit_code,'stdout':c.stdout,'stderr':c.stderr})
                        save(case_dir / 'collection.json', collections)
                    started = time.perf_counter()
                    result = raw_exec(sid, command, timeout=timeout)
                    logs.append({'command':command,'exit_code':result.exit_code,'duration_seconds':time.perf_counter()-started,
                                 'stdout':result.stdout,'stderr':result.stderr})
                    save(case_dir / 'commands.json', logs)
                    return result
                manager.exec = exec_logged

                def install_checked(docker, sid, repo='', *, fast_path=True, config=None):
                    original_install(docker, sid, repo, fast_path=fast_path, config=config)
                    if mode != 'isolated_missing_deps' or sid in fixed_ids:
                        return
                    fixed_ids.add(sid)
                    probe = raw_exec(sid, 'cd /workspace && python3 -s -c ' + shlex.quote(PROBE), timeout=60)
                    before = json.loads(probe.stdout.strip().splitlines()[-1])
                    save(case_dir / 'imports_before_install.json', before)
                    paths = docker.sandboxes[sid]
                    target = Path(before['purelib']).resolve()
                    venv = paths['venv'].resolve()
                    assert target.is_relative_to(venv), 'Refusing installation outside isolated sandbox venv.'
                    # The complete resolved wheel set is installed locally, never into the host.
                    wheel_paths=[str(wheel_dir/name) for name in sorted(manifest['dependency_wheels'])]
                    command=[sys.executable,'-m','pip','install','--no-index','--no-deps',
                             '--disable-pip-version-check','--no-compile','--upgrade','--target',str(target),*wheel_paths]
                    p=subprocess.run(command,text=True,capture_output=True,timeout=180)
                    install_records.append({'command':command,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
                    save(case_dir/'dependency_install.json',install_records)
                    if p.returncode:
                        raise RuntimeError('Bundled sandbox dependency installation failed; inspect dependency_install.json')
                    check=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(PROBE),timeout=60)
                    after=json.loads(check.stdout.strip().splitlines()[-1])
                    save(case_dir/'imports_after_install.json',after)
                    required=['dirty_equals','inline_snapshot','pytest']
                    failed=[m for m in required if not after['modules'][m]['ok']]
                    if failed:
                        install_records.append({'returncode':1,'post_install_failed_modules':failed})
                        save(case_dir/'dependency_install.json',install_records)
                        raise RuntimeError('Post-install imports failed: '+', '.join(failed))


                verification.install_test_dependencies = install_checked
                # models is deliberately unused: verify_task never enters model/agent execution.
                config = EvalConfig(tasks_path=data_dir/'tasks.jsonl', snapshots_dir=data_dir/'snapshots',
                                    results_dir=case_dir/'harness', submission_dir=case_dir, models=None,
                                    sandbox='subprocess', wheels_dir=data_dir/'wheels',
                                    timeout_seconds=120, verification_timeout_seconds=300, verbose=False)
                snap, base_snap, snap_patch = resolve_task_snapshot_paths(data_dir/'snapshots', tid, task.repo)
                started = time.perf_counter()
                print(f'{mode}: {tid} / {patch_kind}', flush=True)
                handler = logging.FileHandler(case_dir/'harness.log', encoding='utf-8')
                logging.getLogger().addHandler(handler)
                row = {'mode':mode,'instance_id':tid,'patch_kind':patch_kind}
                try:
                    result = await verification.verify_task(manager, config, task, snap,
                                  base_snapshot_path=base_snap, patch_path=snap_patch, agent_patch=patch,
                                  start_time=time.perf_counter())
                    dumped = result.model_dump(mode='python')
                    save(case_dir/'result.json', dumped)
                    text = result.test_output or ''
                    (case_dir/'verification.txt').write_text(text, encoding='utf-8')
                    row.update(resolved=bool(result.resolved), exit_code=result.test_exit_code,
                               error=str(getattr(result,'error',None) or getattr(result,'error_message',None) or ''),
                               missing_modules=';'.join(sorted(set(re.findall(r"No module named ['\"]([^'\"]+)", text)))),
                               collection_exit_code=collections[-1]['exit_code'] if collections else None,
                               diagnostic_install_failed=any(x['returncode'] != 0 for x in install_records))
                except Exception as exc:
                    (case_dir/'exception.txt').write_text(traceback.format_exc(), encoding='utf-8')
                    row.update(resolved=False, exit_code=None, error=f'{type(exc).__name__}: {exc}', diagnostic_install_failed=any(x['returncode'] != 0 for x in install_records))
                finally:
                    verification.install_test_dependencies = original_install
                    logging.getLogger().removeHandler(handler)
                    handler.close()
                    for sid in list(manager.sandboxes):
                        await asyncio.to_thread(manager.stop, sid)
                row['duration_seconds'] = round(time.perf_counter()-started, 2)
                rows.append(row)
                save(output_dir/'case_metrics.json', rows)
                print(row, flush=True)
    save(output_dir/'summary.json', {'cases_expected':12,'cases_completed':len(rows), 'model_loaded':False,
         'note':'Diagnostic verification cases, not a leaderboard score. Reference controls contain public solutions, not model predictions.',
         'stock_reference_passed':sum(r['resolved'] for r in rows if r['mode']=='stock' and r['patch_kind']=='reference_control'),
         'remediated_reference_passed':sum(r['resolved'] for r in rows if r['mode']=='isolated_missing_deps' and r['patch_kind']=='reference_control')})
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (output_dir/'case_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return rows
