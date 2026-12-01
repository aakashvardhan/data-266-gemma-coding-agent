"""Score frozen benchmark candidates in clean CPU verification sandboxes."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

INPUT = Path('/kaggle/input')
DATA = INPUT / 'competitions/gemma-4-developer-agent'
WHEELHOUSE = INPUT / 'datasets/metric/gemma-4-developer-agent-wheelhouse'
OUTPUT = Path('/kaggle/working/results')
INPUT_SLUG = 'gemma-verifier-replay-inputs'
BUNDLE_SHA = '3fa02d275a5dc3e44ca0b0440c26b07f2d8c2addd6de28f2f8cbb8fd74349a3d'
HARNESS_SHA = '9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3'
TEST_ENV = 'PYTHONPATH=/workspace/src:/workspace PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1'
PIP_ENV = os.environ | {'PIP_CONFIG_FILE': '/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')



TASK_SOURCE_SHA = 'e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6'
TEST_WHEELS = {'asttokens-3.0.2-py3-none-any.whl': '9da13157f5b28becde0bd374fc677dcd3c290614264eff096f167c469cd9f933', 'blinker-1.9.0-py3-none-any.whl': 'ba0efaa9080b619ff2f3459d1d500c57bddea4a6b424b60a91141db6fd2f08bc', 'brotlicffi-1.2.1.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl': '0a7281a39de91432e90c27ab9c4f9feb3a9cf33fda3873534c2a88270d9f60a2', 'cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl': 'c1453022f490d2459a11819d83ad1d586e9ff65a12ac3e705ffebd46d3685dcf', 'click-8.5.1-py3-none-any.whl': '8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37', 'decorator-5.3.2-py3-none-any.whl': 'd3fb2a434ac31e231d14175ecbda823d83f26b7e45270cd7cd4d0350264b79e2', 'dirty_equals-0.11-py3-none-any.whl': 'b1d7093273fc2f9be12f443a8ead954ef6daaf6746fd42ef3a5616433ee85286', 'executing-2.3.0-py3-none-any.whl': '736e859c9f8701f11fcf516856f26f562e04776387824b43a35a1dfe21c84122', 'flask-3.1.3-py3-none-any.whl': 'f4bcbefc124291925f1a26446da31a5178f9483862233b23c0c96a20701f670c', 'greenlet-3.5.6-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl': '975736b002ed080d124cf81a79cb7e05cb26d6b3f5c7a7b651c0fcce70353aa1', 'httpbin-0.10.4-py2.py3-none-any.whl': '71862093f371c3a39cfcdcd2f073aaf610b6433f9d4c0130248e676453fca65d', 'iniconfig-2.3.1-py3-none-any.whl': '9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7', 'inline_snapshot-0.37.0-py3-none-any.whl': 'c2c7c48d102abb1cd3465469cddcb5e167b0ea89e17ad47ea545d003c3c30eb1', 'itsdangerous-2.2.0-py3-none-any.whl': 'c6242fc49e35958c8b15141343aa660db5fc54d4f13a1db01a3f5891b98700ef', 'jinja2-3.1.6-py3-none-any.whl': '85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67', 'markdown_it_py-4.3.0-py3-none-any.whl': '7aa1511a46c39138de78d9eba92ce47e63124d8003fc98b3a351909e04239efa', 'markupsafe-3.0.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl': '8e124f974786f831d6043728e38296969d3579db8896fe004682f5758e613581', 'mdurl-0.1.2-py3-none-any.whl': '84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8', 'packaging-26.4-py3-none-any.whl': '81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2', 'pluggy-1.7.0-py3-none-any.whl': '7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec', 'pycparser-3.12-py3-none-any.whl': 'a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e', 'pygments-2.21.0-py3-none-any.whl': '2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9', 'pytest-9.2.0-py3-none-any.whl': '07acdcf88ec174f907dc01af70bf52d49b014bbab03faeeade31c96b18c2e588', 'pytest_httpbin-2.1.0-py3-none-any.whl': 'b3bf7346cc2ad231447189cd85b458e341056684a7a69d69533dd29692209cdd', 'rich-15.0.0-py3-none-any.whl': '33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb', 'six-1.17.0-py2.py3-none-any.whl': '4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274', 'typing_extensions-4.16.0-py3-none-any.whl': '481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8', 'werkzeug-3.1.9-py3-none-any.whl': '6392e50c78460ba618e5b21f08a71f59c99ce99cdc6cf6e3dd7e6ccca8754fab'}
DEPENDENCIES = {'fastapi/fastapi': ['inline-snapshot==0.37.0', 'dirty-equals==0.11'], 'psf/requests': ['pytest-httpbin==2.1.0', 'httpbin==0.10.4']}
PROTOCOL_SHA = '4cd1436e59d315c53bd5f3a44aaf4cacabba63843b24ccdf66e5dfe90a958b75'
GENERATION_REF = 'aakashv100/gemma-verifier-v3-screening-base/1'
GENERATION_SHA = 'd498640de25a27cc6300ba89e9e978265ff7272a572e75659f38497ee2b9a36f'
FROZEN = [{'instance_id': 'rich_3675', 'repo': 'Textualize/rich', 'base_commit': 'edc6b0a39b6df1c0e26d409bb5c5eda7149b2de6', 'patch_sha256': 'd4ba3af6c6f3e60a1b882d81b9395bd70ee04fce225ff8c5ba0e85d3b2b6c14b', 'original_replay_head': '69c985807ebbd533a8080c95fea0ea38e1c9a058'}, {'instance_id': 'rich_3043', 'repo': 'Textualize/rich', 'base_commit': '8a616de8e25db3c93abaaa220c493d80878de69d', 'patch_sha256': 'a5e3b3ed0b744fdf19a67f4f69fd87f94b93afbc6d4bddc8cc2b93c17947af8d', 'original_replay_head': 'c41239b93ac0e9af2f4e3890dfb807f942b31f89'}, {'instance_id': 'fastapi_14266', 'repo': 'fastapi/fastapi', 'base_commit': '2cf04ee30db9df2db04a5b1e0d2c625dfbf1a211', 'patch_sha256': '2f9d0a6f670eaad5ad91f752d7c1dec528caf48a006dafa63019418233a64c5b', 'original_replay_head': 'f5620330aee0cd95db29764068a13f945a07ea3a'}, {'instance_id': 'fastapi_12942', 'repo': 'fastapi/fastapi', 'base_commit': '27c0f7e75fc0ce26ca75295d455eb36f0ca033d3', 'patch_sha256': '53c79b9c6c8fd898083f65cda9f91833e39010b8c6e9ee28dfcc885484ffc3cd', 'original_replay_head': '8c426cdec82445a3f69c8af6ae991ab26d10ea80'}, {'instance_id': 'fastapi_14953', 'repo': 'fastapi/fastapi', 'base_commit': 'd2c17b603d2f986d5f3800d3bf24acba8e1f485b', 'patch_sha256': 'fd897c9893dcafaeac60dedbd6cdaafe8e14cb2503637b1fd496b9df58313f74', 'original_replay_head': '30b9582066c9fd9b10bd0195ff5dc86fe6c45f3e'}, {'instance_id': 'fastapi_14609', 'repo': 'fastapi/fastapi', 'base_commit': '1b3bea8b6be2220cc1544653ea785d2134fcb35b', 'patch_sha256': '1d24b7cf997a38e9c87bc68fbce5f2409a72cf3165c234a08289819e139d65e3', 'original_replay_head': 'b3af7c3facfc097b7b9ca9a26e4c7d39a7290e53'}, {'instance_id': 'rich_3468', 'repo': 'Textualize/rich', 'base_commit': 'ae15db600976a7999d21653002f338d0761b180c', 'patch_sha256': None, 'original_replay_head': 'fcef37bb822199c9cff89a41d390be13771a5076'}, {'instance_id': 'rich_3130', 'repo': 'Textualize/rich', 'base_commit': '720800e6930d85ad027b1e9bd0cbb96b5e994ce3', 'patch_sha256': '9a32bfdffc5b2f222712bcfcc02328fd26bd8fd5e16d8cf57026e80bfb5bd521', 'original_replay_head': '8db069ab75a179c4ea9f5f5be7ac4967ffabbd55'}, {'instance_id': 'fastapi_15745', 'repo': 'fastapi/fastapi', 'base_commit': '016ab760faba1813ba235d5582a014a58bd2f417', 'patch_sha256': None, 'original_replay_head': 'c33a827f16ea5fae00654083dc217fa029bff387'}, {'instance_id': 'fastapi_15280', 'repo': 'fastapi/fastapi', 'base_commit': '6ee87478d821171139264cd9cd17cbd2232934ce', 'patch_sha256': None, 'original_replay_head': 'a0101b91a98677e24a48f69be8a96b05fb7a1ba0'}, {'instance_id': 'rich_4077', 'repo': 'Textualize/rich', 'base_commit': '58ac15120fe254886c10d6253667733c83604cb4', 'patch_sha256': 'c03f5e8ec27106ccaf1f599e60170dbd0eca5d644c9cc0237c0378572d359e01', 'original_replay_head': '11cdcf5c9e81f42d4e9b2e3981bc8f67ed44b18e'}, {'instance_id': 'rich_4076', 'repo': 'Textualize/rich', 'base_commit': '9cb198944f8184df92217efc8b20d3fffa4b4fa0', 'patch_sha256': 'de3f1ec54a770446ac2712c5db90a05e9b8a0a97899b5b8becf0a58a7c0d5377', 'original_replay_head': '72ac4159f043ca841dcd74b6c170572bec398152'}, {'instance_id': 'rich_2725', 'repo': 'Textualize/rich', 'base_commit': '577def22dd83b999c5937cb2bf2ed49600943325', 'patch_sha256': '3aa1f59705e4816554ba96fe0d1d724fef6ec1efd45b48bda8179fc69bd78f58', 'original_replay_head': '6584865920674ea553dec27025a4555bef2e64f8'}, {'instance_id': 'rich_3953', 'repo': 'Textualize/rich', 'base_commit': '1d402e0c59f8765e420a5a4440eb2fca7465d1ae', 'patch_sha256': 'a0e8acb80580ba6a3cbb3230e920f540df7c90de05df7d43c7aed5e5545ae2c5', 'original_replay_head': '1a7b6f0bc88d886aebd01c071c37764a0b05197e'}, {'instance_id': 'rich_3782', 'repo': 'Textualize/rich', 'base_commit': '3b70db5a2997de191f7db3e422dbe4da35ca1c95', 'patch_sha256': 'd7dbc6bfb9e7adfdd43fb9f82c58ba48852678c1da8ac2dd1fd7ebb166013981', 'original_replay_head': '3234f58e3bf9afb460de7f8c121440535e556967'}, {'instance_id': 'fastapi_13537', 'repo': 'fastapi/fastapi', 'base_commit': '3b4b5ab8c819dce27fbaf0aa0a9c74b7f3255ec0', 'patch_sha256': '38a640d817bea100f64328dc36ca521cece8965a0cf62f370a04cfcdc87878e3', 'original_replay_head': '7a92a11c9b34578665a7170a153036e1ff40c446'}, {'instance_id': 'fastapi_11355', 'repo': 'fastapi/fastapi', 'base_commit': '811fa898752e7f5697733a2958ff79ad8dfb5276', 'patch_sha256': '1492a2e10c315ab8592a25b2f62d2ea83b20f77e5215d812a4701611e95250fe', 'original_replay_head': '0fe17a378bd8ef86c058f320fc9e85402e185d8e'}, {'instance_id': 'fastapi_13207', 'repo': 'fastapi/fastapi', 'base_commit': '5126e099bdda51f261fd5a101b5f914991d31897', 'patch_sha256': 'ff2ade6c7d0d34dbfb72180556f65b6e65dc6b979b293c5fd13d800de87173f4', 'original_replay_head': 'ffb3e57f0dd094517257de0cffed7f89f396cd34'}, {'instance_id': 'fastapi_14605', 'repo': 'fastapi/fastapi', 'base_commit': '6b53786f626db95a42fd0f66afd360bab161f4b1', 'patch_sha256': 'd8af4eca9afcd96b040959b7c1a715f5566e81255bcc185465f2b0ab71c55a26', 'original_replay_head': '02b2e8480c8987116e17b8abf656bdbf960006ca'}, {'instance_id': 'fastapi_14186', 'repo': 'fastapi/fastapi', 'base_commit': '6e49dc029541aaa896fa63c47647ccd3f066df67', 'patch_sha256': '0fca3eb0cc1a22e881a1404f02fa027fca1dabadb2e7ea73839edfde7ce78817', 'original_replay_head': '2a1c74c53889f51dd07b86d3e4130654467cf080'}, {'instance_id': 'fastapi_14794', 'repo': 'fastapi/fastapi', 'base_commit': '464c359bb03f7ba72330198cc9f44df36194837d', 'patch_sha256': '05817483a43cbc80f9fe3ddd2f20948295987c8db9337f3bf27f9cb985783b3c', 'original_replay_head': '51d81810bfab691867b27b333d571f7d5c0ffaec'}, {'instance_id': 'requests_7309', 'repo': 'psf/requests', 'base_commit': '7407309c8a8a73aa2f4337184025d440bbedab7a', 'patch_sha256': 'f84805d4ceeff8a61256d72eae21a4a2ce610e0585e4a43f61d77730b8885826', 'original_replay_head': '9c4881dc9e15b24186eb7d542752e6c554156222'}, {'instance_id': 'requests_6589', 'repo': 'psf/requests', 'base_commit': '7a13c041dbef42f9f3feb14110f02626f6892e9a', 'patch_sha256': 'ac00e9129197a670e9ac3184237c3e2fdfa1060869361bac799616fa7848c40a', 'original_replay_head': 'a94a8d3fc6c5c3490749b062094afcb7e9e95fcf'}, {'instance_id': 'httpx_3672', 'repo': 'encode/httpx', 'base_commit': '4acf5c2c37714cc63b5cf71b3e284fca83c90311', 'patch_sha256': '364dd0f1b94210787bb7d8c2c98ea9f2ec67882ed03f58103fece2d80c93698c', 'original_replay_head': '3bc07e1fffda850cf92e597a1fc328c5f1b32d47'}]


def install_harness():
    assert sys.version_info[:2] == (3, 12), sys.version
    harness = WHEELHOUSE / 'swegemma-0.2.11-py3-none-any.whl'
    assert sha256(harness.read_bytes()).hexdigest() == HARNESS_SHA
    wheels = [
        harness,
        *[next(WHEELHOUSE.glob(name + '-*.whl')) for name in (
            'adk_eval_core', 'adk_submission', 'google_adk', 'google_genai',
        )],
    ]
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
         '--force-reinstall', *map(str, wheels)],
        env=PIP_ENV, check=True, timeout=120,
    )


def junit_totals(report):
    suites = list(ElementTree.fromstring(report).iter('testsuite'))
    return {
        key: sum(int(suite.get(key, '0')) for suite in suites)
        for key in ('tests', 'failures', 'errors', 'skipped')
    }


async def run_case(manager, config, task, record, arm, candidate, wheels, dependencies):
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness import verification

    folder = OUTPUT / task.instance_id / arm
    folder.mkdir(parents=True, exist_ok=True)
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'base_commit': task.base_commit,
        'arm': arm,
        'diff_sha256': sha256(candidate).hexdigest() if candidate else None,
        'phase': 'snapshot setup',
    }
    module = task.repo_name
    original_extract = verification.extract_snapshot
    original_exec = verification.sandbox_exec
    snapshot, base_snapshot, incremental = resolve_task_snapshot_paths(
        config.snapshots_dir, task.instance_id, task.repo,
    )

    def prepare(docker, sandbox_id, *args, **kwargs):
        original_extract(docker, sandbox_id, *args, **kwargs)
        paths = docker.sandboxes[sandbox_id]
        workspace = paths['workspace']
        git = ['git', '-C', str(workspace)]
        row['snapshot_head'], row['snapshot_tree'] = subprocess.check_output(
            git + ['rev-parse', 'HEAD', 'HEAD^{tree}'], text=True, timeout=10,
        ).splitlines()
        prior_head = record.get('original_replay_head')
        if prior_head and row['snapshot_head'] != prior_head:
            raise verification.ContainerSetupError('Snapshot HEAD differs from the original replay')
        if candidate:
            row['phase'] = 'strict patch check'
            check = subprocess.run(git + ['apply', '--check', '-'], input=candidate,
                                   capture_output=True, timeout=10)
            row['strict_apply_exit_code'] = check.returncode
            if check.returncode:
                raise verification.ContainerSetupError(check.stderr.decode(errors='replace'))
        if dependencies:
            row['phase'] = 'test dependency setup'
            installed = subprocess.run(
                [sys.executable, '-m', 'pip', '--python', str(paths['venv'] / 'bin/python3'),
                 'install', '--no-index', '--only-binary=:all:', '--find-links', str(wheels),
                 '--report', str(folder / 'dependencies.json'), *dependencies],
                env=PIP_ENV, capture_output=True, text=True, timeout=90,
            )
            (folder / 'dependency-setup.log').write_text(installed.stdout + installed.stderr)
            row['dependency_exit_code'] = installed.returncode
            if installed.returncode:
                raise verification.ContainerSetupError('Pinned test dependency installation failed')
        row['phase'] = 'candidate and official test setup'

    async def run_pytest(docker, sandbox_id, command, **kwargs):
        if 'python3 -s -m pytest ' not in command:
            return await original_exec(docker, sandbox_id, command, **kwargs)
        row['phase'] = 'import probe'
        probe = f"""from importlib.util import find_spec
from pathlib import Path
spec = find_spec({module!r})
origin = Path(spec.origin).resolve() if spec and spec.origin else None
print(origin)
assert origin is not None and origin.is_relative_to(Path.cwd().resolve()), origin
"""
        checked = await original_exec(
            docker, sandbox_id,
            f'cd /workspace && {TEST_ENV} python3 -s -c {shlex.quote(probe)}',
            timeout=20,
        )
        row['import_origin'] = checked.stdout.strip()
        row['import_probe_exit_code'] = checked.exit_code
        if checked.exit_code:
            (folder / 'import-probe.log').write_text(checked.stdout + checked.stderr)
            raise verification.ContainerSetupError('Package origin is outside the snapshot or unavailable')
        row['phase'] = 'pytest'
        command = command.replace('PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1', TEST_ENV, 1)
        result = await original_exec(docker, sandbox_id, command, **kwargs)
        report = re.search(r'--junitxml=(/tmp/_swegemma_junit_[a-f0-9]+\.xml)', command)
        if report:
            captured = await original_exec(docker, sandbox_id, f'cat {shlex.quote(report[1])}')
            if captured.exit_code == 0 and captured.stdout.strip():
                (folder / 'junit.xml').write_text(captured.stdout, encoding='utf-8')
                try:
                    row['junit'] = junit_totals(captured.stdout)
                except ElementTree.ParseError:
                    row['junit_error'] = 'Malformed JUnit XML'
        return result

    started = time.perf_counter()
    try:
        with (
            patch.object(verification, 'extract_snapshot', prepare),
            patch.object(verification, 'sandbox_exec', run_pytest),
        ):
            result = await verification.verify_task(
                manager, config, task, snapshot,
                base_snapshot_path=base_snapshot, patch_path=incremental,
                agent_patch=candidate.decode('utf-8'), start_time=started,
            )
        row.update(resolved=result.resolved, test_exit_code=result.test_exit_code, error=result.error)
        (folder / 'verification.log').write_text(result.test_output, encoding='utf-8')
    except Exception as error:
        row.update(resolved=False, test_exit_code=None, error=f'{type(error).__name__}: {error}')
        logging.exception('Verification stopped during %s for %s/%s', row['phase'], task.instance_id, arm)

    row['total_seconds'] = time.perf_counter() - started
    write_json(folder / 'metrics.json', row)
    print(json.dumps(row), flush=True)
    return row


async def score(source, wheel_input):
    from dataclasses import replace
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks

    tasks_path = DATA / 'tasks.jsonl'
    if sha256(tasks_path.read_bytes()).hexdigest() != TASK_SOURCE_SHA:
        raise ValueError('Task catalog differs from the frozen benchmark')
    tasks = {t.instance_id: t for t in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots',
        results_dir=OUTPUT, submission_dir=DATA / 'sample_submission',
        models=ModelRegistry(), sandbox='subprocess', wheels_dir=DATA / 'wheels',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    rows = []
    for record in FROZEN:
        issue = record['instance_id']
        task = replace(tasks[issue], patch='', hints_text='')
        assert (task.base_commit, task.repo) == (record['base_commit'], record['repo'])
        candidate = (source / issue / 'a1.diff').read_bytes()
        fingerprint = sha256(candidate).hexdigest() if candidate else None
        if fingerprint != record['patch_sha256']:
            raise ValueError(f'{issue}: mounted candidate differs from the frozen diff')
        if not candidate:
            continue
        rows.append(await run_case(
            manager, config, task, record, 'candidate', candidate, wheel_input,
            DEPENDENCIES.get(task.repo, []),
        ))
        write_json(OUTPUT / 'replay-metrics.json', rows)
    write_json(OUTPUT / 'replay-metrics.json', rows)


def main():
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    install_harness()
    owner, slug, _ = GENERATION_REF.split('/')
    source_paths = [
        INPUT / 'notebooks' / owner / slug,
        INPUT / 'datasets' / owner / slug,
        INPUT / slug,
    ]
    source = next(cand for base in source_paths for cand in (base / 'results', base)
                  if (cand / 'generation-metrics.json').is_file())
    if sha256((source / 'generation-metrics.json').read_bytes()).hexdigest() != GENERATION_SHA:
        raise ValueError('Mounted generation metrics differ from the frozen run')
    write_json(OUTPUT / 'replay-provenance.json', {
        'generation_ref': GENERATION_REF,
        'generation_sha256': GENERATION_SHA,
        'protocol_sha256': PROTOCOL_SHA,
    })
    dataset_paths = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
    staged = next(path for path in dataset_paths if path.is_dir())
    archive = staged / 'replay-inputs.zip'
    with TemporaryDirectory(prefix='screening-wheelhouse-') as directory:
        if archive.is_file():
            if sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA:
                raise ValueError('Private wheel bundle differs from the audited CPU replay')
            with ZipFile(archive) as bundle:
                for name in TEST_WHEELS:
                    bundle.extract('wheels/' + name, directory)
            staged = Path(directory)
        wheels = staged / 'wheels'
        for name, digest in TEST_WHEELS.items():
            if sha256((wheels / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Unexpected test wheel {name}')
        asyncio.run(score(source, wheels))


if __name__ == '__main__':
    main()
