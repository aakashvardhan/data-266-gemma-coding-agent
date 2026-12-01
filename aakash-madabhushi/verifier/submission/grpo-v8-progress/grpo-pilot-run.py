"""Score frozen benchmark candidates in clean CPU verification sandboxes."""

import asyncio
from dataclasses import replace
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import time
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

INPUT = Path('/kaggle/input')
DATA = INPUT / 'competitions/gemma-4-developer-agent'
WHEELHOUSE = INPUT / 'datasets/metric/gemma-4-developer-agent-wheelhouse'
OUTPUT = Path('/kaggle/working/results')
INPUT_SLUG = 'gemma-verifier-replay-inputs'
LOCK_SHA = '8823e89be6faf8d073afd32d7e3b7bca870283beafac8f8b9db615b9ba2fff8d'
BUNDLE_SHA = '3fa02d275a5dc3e44ca0b0440c26b07f2d8c2addd6de28f2f8cbb8fd74349a3d'
HARNESS_SHA = '9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3'
SMOKE_ONLY = False
SMOKE_TASKS = {'fastapi_12942', 'fastapi_14953', 'requests_6589', 'httpx_3672'}
TEST_ENV = 'PYTHONPATH=/workspace/src:/workspace PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1'
PIP_ENV = os.environ | {'PIP_CONFIG_FILE': '/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')



from difflib import unified_diff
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



CATALOG_SHA = 'e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6'
ADMITTED = [{'instance_id': 'fastapi_14371', 'repo': 'fastapi/fastapi', 'base_commit': '3fe6522aaed4d36d6a38175a4a8137ee0fc62451', 'snapshot_head': '866934f72afadb30e089023486fafed33bad5267', 'snapshot_tree': 'e4d3c6d1460c2caf98efb6eb549d085464acc0df', 'snapshot_inputs': {'archive': {'path': 'fastapi_14371.tgz', 'sha256': '4906c80c268d4bca86b07fdbc7b5ee25c0162f3a884e4ea26541a3492039ca57'}}, 'testcases_sha256': 'cc905ff79f5560471e99118f0c832f8a996455a71dc004271d2f91c10030b5b1', 'prompt_sha256': 'cc8475fecd6f99778f0f7540606bdc015318c7ff95c587e3fb30311e2770aae2', 'base_junit': {'tests': 744, 'failures': 207, 'errors': 0, 'skipped': 0}}, {'instance_id': 'rich_3535', 'repo': 'Textualize/rich', 'base_commit': '0f2f51b872d14588de3a65968f5cdde6fb5694a3', 'snapshot_head': 'a7f2ec8adea6553ec4af30a076b849e0fe148cde', 'snapshot_tree': '95510465f3f645237b668e7719a5749f1c6ad6e2', 'snapshot_inputs': {'archive': {'path': 'rich_3535.tgz', 'sha256': '56a32aaa56ec7e81487f096ed90716dcc3ddb0ef5b6d0563e643b4ffccbc9dce'}}, 'testcases_sha256': '3acb6a4c8217c72a5b9c4003766210655ea0ca9b13e1bbaa8763d639584e45f8', 'prompt_sha256': '8a77696aac875054e28ff408e6eb5d178e92b242fb8defbcf3fef56ac6e47a74', 'base_junit': {'tests': 8, 'failures': 1, 'errors': 0, 'skipped': 0}}, {'instance_id': 'rich_3470', 'repo': 'Textualize/rich', 'base_commit': '0ba607dc080c9f102b5ae5346bcdb70d6e9c969d', 'snapshot_head': 'eccb1f0d60ebfe7949b167d7793bc35eff9f084e', 'snapshot_tree': '16c19ccbc62f516df962650b5144be4a2fb0ad97', 'snapshot_inputs': {'archive': {'path': 'rich_3470.tgz', 'sha256': '2ac3da705ea7102f7f942449526ff2ebb69d3c2d2930542fef433a290d8549fe'}}, 'testcases_sha256': '0eae83328c36b2615435fd80b872b4f0ed578939f5c89a2f88609e24ae533c98', 'prompt_sha256': '5b9473d9efcd9a0bea1a56df4e9e10a4c50ae0e9a36baf66b5c7a2d20491cf7c', 'base_junit': {'tests': 98, 'failures': 1, 'errors': 0, 'skipped': 0}}, {'instance_id': 'rich_4079', 'repo': 'Textualize/rich', 'base_commit': '19c67b9a3479841e9133bea94607c89ee931d3fc', 'snapshot_head': 'ab1c000bfb9e43dc4f99a4e90d1b89813a54c2a1', 'snapshot_tree': '377db504b576ecd055025b260c341bf714f42c30', 'snapshot_inputs': {'archive': {'path': 'rich_4079.tgz', 'sha256': '37df2d8012d21135955db0e1fa1e27c2b718a4dcd359153e56e4cb69a344fb35'}}, 'testcases_sha256': 'ac065551b7062c0fa64e83ac5a174b541fb68d491e3457ee3a704eb8f6a221f1', 'prompt_sha256': '44317ee9b1e6b5ee3daa3c38a3c82ee293cc4e0555c2415c8a9e48d4ea16ede0', 'base_junit': {'tests': 8, 'failures': 1, 'errors': 0, 'skipped': 0}}]
MAX_PATCH_BYTES = 131072
TASK_KEYS = ('instance_id', 'repo', 'base_commit')
SCREENING = {'ordered_tasks': [{'instance_id': 'rich_3675', 'repo': 'Textualize/rich', 'base_commit': 'edc6b0a39b6df1c0e26d409bb5c5eda7149b2de6'}, {'instance_id': 'rich_3043', 'repo': 'Textualize/rich', 'base_commit': '8a616de8e25db3c93abaaa220c493d80878de69d'}, {'instance_id': 'fastapi_14266', 'repo': 'fastapi/fastapi', 'base_commit': '2cf04ee30db9df2db04a5b1e0d2c625dfbf1a211'}, {'instance_id': 'fastapi_12942', 'repo': 'fastapi/fastapi', 'base_commit': '27c0f7e75fc0ce26ca75295d455eb36f0ca033d3'}, {'instance_id': 'fastapi_14953', 'repo': 'fastapi/fastapi', 'base_commit': 'd2c17b603d2f986d5f3800d3bf24acba8e1f485b'}, {'instance_id': 'fastapi_14609', 'repo': 'fastapi/fastapi', 'base_commit': '1b3bea8b6be2220cc1544653ea785d2134fcb35b'}, {'instance_id': 'rich_3468', 'repo': 'Textualize/rich', 'base_commit': 'ae15db600976a7999d21653002f338d0761b180c'}, {'instance_id': 'rich_3130', 'repo': 'Textualize/rich', 'base_commit': '720800e6930d85ad027b1e9bd0cbb96b5e994ce3'}, {'instance_id': 'fastapi_15745', 'repo': 'fastapi/fastapi', 'base_commit': '016ab760faba1813ba235d5582a014a58bd2f417'}, {'instance_id': 'fastapi_15280', 'repo': 'fastapi/fastapi', 'base_commit': '6ee87478d821171139264cd9cd17cbd2232934ce'}, {'instance_id': 'rich_4077', 'repo': 'Textualize/rich', 'base_commit': '58ac15120fe254886c10d6253667733c83604cb4'}, {'instance_id': 'rich_4076', 'repo': 'Textualize/rich', 'base_commit': '9cb198944f8184df92217efc8b20d3fffa4b4fa0'}, {'instance_id': 'rich_2725', 'repo': 'Textualize/rich', 'base_commit': '577def22dd83b999c5937cb2bf2ed49600943325'}, {'instance_id': 'rich_3953', 'repo': 'Textualize/rich', 'base_commit': '1d402e0c59f8765e420a5a4440eb2fca7465d1ae'}, {'instance_id': 'rich_3782', 'repo': 'Textualize/rich', 'base_commit': '3b70db5a2997de191f7db3e422dbe4da35ca1c95'}, {'instance_id': 'fastapi_13537', 'repo': 'fastapi/fastapi', 'base_commit': '3b4b5ab8c819dce27fbaf0aa0a9c74b7f3255ec0'}, {'instance_id': 'fastapi_11355', 'repo': 'fastapi/fastapi', 'base_commit': '811fa898752e7f5697733a2958ff79ad8dfb5276'}, {'instance_id': 'fastapi_13207', 'repo': 'fastapi/fastapi', 'base_commit': '5126e099bdda51f261fd5a101b5f914991d31897'}, {'instance_id': 'fastapi_14605', 'repo': 'fastapi/fastapi', 'base_commit': '6b53786f626db95a42fd0f66afd360bab161f4b1'}, {'instance_id': 'fastapi_14186', 'repo': 'fastapi/fastapi', 'base_commit': '6e49dc029541aaa896fa63c47647ccd3f066df67'}, {'instance_id': 'fastapi_14794', 'repo': 'fastapi/fastapi', 'base_commit': '464c359bb03f7ba72330198cc9f44df36194837d'}, {'instance_id': 'requests_7309', 'repo': 'psf/requests', 'base_commit': '7407309c8a8a73aa2f4337184025d440bbedab7a'}, {'instance_id': 'requests_6589', 'repo': 'psf/requests', 'base_commit': '7a13c041dbef42f9f3feb14110f02626f6892e9a'}, {'instance_id': 'httpx_3672', 'repo': 'encode/httpx', 'base_commit': '4acf5c2c37714cc63b5cf71b3e284fca83c90311'}], 'pilot_ids': ['fastapi_15588', 'fastapi_15589', 'fastapi_15661'], 'excluded_task_ids': ['requests_6644']}
HOLDOUT = {'ordered_tasks': [{'instance_id': 'fastapi_14786', 'repo': 'fastapi/fastapi', 'base_commit': 'eacbce24c9d299c6a28110d9fc8ac50f53cddb08'}, {'instance_id': 'rich_3506', 'repo': 'Textualize/rich', 'base_commit': '4101991898ee7a09fe1706daca24af5e1e054862'}, {'instance_id': 'rich_3486', 'repo': 'Textualize/rich', 'base_commit': 'd0de442c08df8793c5ff36d9ad322ca5c47fc38c'}, {'instance_id': 'fastapi_14463', 'repo': 'fastapi/fastapi', 'base_commit': 'f2687dc1bb01f4cb62eee90e656b61c38c2aaf6a'}, {'instance_id': 'fastapi_14458', 'repo': 'fastapi/fastapi', 'base_commit': '516169428d2fa189d34318ebc469a082c49c1189'}, {'instance_id': 'rich_3063', 'repo': 'Textualize/rich', 'base_commit': '368e8ad77c95a6bef8f9d332039091d1417296bc'}, {'instance_id': 'fastapi_14873', 'repo': 'fastapi/fastapi', 'base_commit': 'cd31576d5704b6aef1bdadc43770238cd88aad2b'}, {'instance_id': 'requests_7433', 'repo': 'psf/requests', 'base_commit': '0b401c76b6e80a4eecf3c690085b2553f6e261ca'}], 'pilot_ids': ['fastapi_15588', 'fastapi_15589', 'fastapi_15661'], 'previously_excluded_task_ids': ['requests_6644']}
SHAPED_GRPO = True
GRPO_GROUP_KWARGS = {'advantage_mode': 'dr_grpo', 'token_length_norm': 'mean', 'clip_high': 0.28, 'allow_continuous_rewards': True, 'min_group_max_reward': 0.150001, 'deduplicate_scores': True, 'score_timeout_seconds': 360, 'rollback_on_error': True}
REPO_WHEELS = {'fastapi/fastapi': {'asttokens-3.0.2-py3-none-any.whl': '9da13157f5b28becde0bd374fc677dcd3c290614264eff096f167c469cd9f933', 'dirty_equals-0.11-py3-none-any.whl': 'b1d7093273fc2f9be12f443a8ead954ef6daaf6746fd42ef3a5616433ee85286', 'executing-2.3.0-py3-none-any.whl': '736e859c9f8701f11fcf516856f26f562e04776387824b43a35a1dfe21c84122', 'inline_snapshot-0.37.0-py3-none-any.whl': 'c2c7c48d102abb1cd3465469cddcb5e167b0ea89e17ad47ea545d003c3c30eb1'}, 'psf/requests': {'blinker-1.9.0-py3-none-any.whl': 'ba0efaa9080b619ff2f3459d1d500c57bddea4a6b424b60a91141db6fd2f08bc', 'brotlicffi-1.2.1.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl': '0a7281a39de91432e90c27ab9c4f9feb3a9cf33fda3873534c2a88270d9f60a2', 'cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl': 'c1453022f490d2459a11819d83ad1d586e9ff65a12ac3e705ffebd46d3685dcf', 'click-8.5.1-py3-none-any.whl': '8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37', 'decorator-5.3.2-py3-none-any.whl': 'd3fb2a434ac31e231d14175ecbda823d83f26b7e45270cd7cd4d0350264b79e2', 'flask-3.1.3-py3-none-any.whl': 'f4bcbefc124291925f1a26446da31a5178f9483862233b23c0c96a20701f670c', 'httpbin-0.10.4-py2.py3-none-any.whl': '71862093f371c3a39cfcdcd2f073aaf610b6433f9d4c0130248e676453fca65d', 'itsdangerous-2.2.0-py3-none-any.whl': 'c6242fc49e35958c8b15141343aa660db5fc54d4f13a1db01a3f5891b98700ef', 'jinja2-3.1.6-py3-none-any.whl': '85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67', 'markupsafe-3.0.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl': '8e124f974786f831d6043728e38296969d3579db8896fe004682f5758e613581', 'pycparser-3.12-py3-none-any.whl': 'a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e', 'pytest_httpbin-2.1.0-py3-none-any.whl': 'b3bf7346cc2ad231447189cd85b458e341056684a7a69d69533dd29692209cdd', 'six-1.17.0-py2.py3-none-any.whl': '4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274', 'werkzeug-3.1.9-py3-none-any.whl': '6392e50c78460ba618e5b21f08a71f59c99ce99cdc6cf6e3dd7e6ccca8754fab'}}
def validate_split(training, screening, holdout, catalog=None):
    reserved_rows = screening['ordered_tasks'] + holdout['ordered_tasks']
    reserved = {row['instance_id'] for row in reserved_rows}
    for split in (screening, holdout):
        for field in ('pilot_ids', 'excluded_task_ids', 'previously_excluded_task_ids'):
            reserved.update(split.get(field, ()))
    reserved_checkouts = {(row['repo'], row['base_commit']) for row in reserved_rows}
    by_id = None if catalog is None else {row['instance_id']: row for row in catalog}
    if by_id is not None:
        reserved_checkouts.update((by_id[issue]['repo'], by_id[issue]['base_commit']) for issue in reserved)
    ids, checkouts = set(), set()
    for row in training:
        issue = row['instance_id']
        checkout = (row['repo'], row['base_commit'])
        if by_id is not None and any(by_id[issue][key] != row[key] for key in TASK_KEYS):
            raise ValueError(f'{issue}: training task metadata differs from the catalog')
        if issue in reserved or checkout in reserved_checkouts or issue in ids or checkout in checkouts:
            raise ValueError(f'{issue}: duplicate or reserved training issue or checkout')
        ids.add(issue)
        checkouts.add(checkout)


def snapshot_inputs(snapshots, record, resolve, cached):
    archive, base, overlay = resolve(snapshots, record['instance_id'], record['repo'])
    if (base is not None and archive != base) or (base is None and overlay is not None):
        raise ValueError(f"Unexpected snapshot archive layout for {record['instance_id']}")
    inputs = {}
    for name, path in (('archive', archive), ('overlay', overlay)):
        if path is None:
            continue
        path = path.resolve(strict=True)
        relative = path.relative_to(snapshots.resolve(strict=True)).as_posix()
        if path not in cached:
            with path.open('rb') as source:
                cached[path] = file_digest(source, 'sha256').hexdigest()
        inputs[name] = {'path': relative, 'sha256': cached[path]}
    if 'archive' not in inputs:
        raise ValueError(f"No snapshot archive for {record['instance_id']}")
    return inputs


def testcase_statuses(report):
    tests = {}
    for case in ElementTree.parse(report).iter('testcase'):
        key = (case.attrib.get('classname', ''), case.attrib['name'])
        if key in tests:
            raise ValueError(f'Duplicate JUnit test identity {key}')
        outcomes = [tag for tag in ('skipped', 'failure', 'error') if case.find(tag) is not None]
        if len(outcomes) > 1:
            raise ValueError(f'Conflicting outcomes for JUnit test {key}')
        tests[key] = outcomes[0] if outcomes else 'pass'
    return tests


def testcase_fingerprint(tests):
    records = [(*identity, outcome == 'skipped') for identity, outcome in sorted(tests.items())]
    return sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


def report_counts(tests):
    outcomes = list(tests.values())
    return dict(tests=len(tests), skipped=outcomes.count('skipped'),
                failures=outcomes.count('failure'), errors=outcomes.count('error'))


def reward(label):
    return {
        'label': label,
        'reward': 1 if label == 'solved' else (
            0 if label in {'assertion_fail', 'apply_fail', 'empty'} else None
        ),
    }


def shaped_reward(label, *, junit_counts=None, base_junit_counts=None):
    """Compute a shaped reward in [0, 1] alongside the strict binary reward."""
    if label == 'runner_error':
        return {'label': label, 'reward': None, 'binary_reward': None}
    if label in {'empty', 'apply_fail'}:
        return {'label': label, 'reward': 0.0, 'binary_reward': 0}
    if label == 'solved':
        return {'label': label, 'reward': 1.0, 'binary_reward': 1}
    if label == 'assertion_fail':
        progress = 0.0
        if (base_junit_counts and base_junit_counts.get('failures', 0) > 0
                and junit_counts and 'failures' in junit_counts):
            base_fail = base_junit_counts['failures']
            cand_fail = junit_counts['failures']
            progress = max(0.0, min(1.0, (base_fail - cand_fail) / base_fail))
        elif junit_counts and junit_counts.get('tests', 0) > 0:
            tests = junit_counts['tests']
            failures = junit_counts.get('failures', 0)
            errors = junit_counts.get('errors', 0)
            skipped = junit_counts.get('skipped', 0)
            progress = max(0.0, min(1.0, (tests - failures - errors - skipped) / max(1, tests - skipped)))
        return {'label': label, 'reward': round(0.15 + 0.35 * progress, 6), 'binary_reward': 0}
    raise ValueError(f'Unknown reward label: {label!r}')


def classify_replay(record, result, tests):
    if result.error or not tests or testcase_fingerprint(tests) != record['testcases_sha256']:
        return reward('runner_error')
    counts = report_counts(tests)
    if counts['errors'] or counts['tests'] == counts['skipped']:
        return reward('runner_error')
    if result.resolved and result.test_exit_code == 0 and not counts['failures']:
        return reward('solved')
    if not result.resolved and result.test_exit_code == 1 and counts['failures']:
        return reward('assertion_fail')
    return reward('runner_error')


def _normalize_hunks(hunks_text):
    """Validate and recount one or more unified diff hunks."""
    if not hunks_text.startswith('@@ '):
        return None
    all_lines = hunks_text.split('\n')
    hunks = []
    current_header = None
    current_body = []
    for line in all_lines:
        if line.startswith('@@ '):
            if current_header is not None:
                hunks.append((current_header, current_body))
            current_header = line
            current_body = []
        else:
            current_body.append(line)
    if current_header is not None:
        hunks.append((current_header, current_body))
    if not hunks:
        return None
    normalized_parts = []
    for header, lines in hunks:
        hunk = re.fullmatch(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))?( @@.*)', header, re.ASCII)
        if hunk is None or not lines:
            return None
        for line in lines:
            if line == '\\ No newline at end of file':
                continue
            if not line.startswith((' ', '-', '+')) or line.startswith(('--- ', '+++ ')):
                return None
        old_start, old_count, new_start, new_count, suffix = hunk.groups()
        old = str(sum(line.startswith((' ', '-')) for line in lines))
        new = str(sum(line.startswith((' ', '+')) for line in lines))
        if (old, new) != (old_count or '1', new_count or '1'):
            header = f'@@ -{old_start},{old} +{new_start},{new}{suffix}'
        normalized_parts.append(header)
        normalized_parts.extend(lines)
    return '\n'.join(normalized_parts)


def normalize_plain_diff(patch_text):
    """Normalize the paths and hunk counts of an unprefixed single- or multi-file unified diff."""
    sections = re.split(r'(?m)(?=^--- (?!/dev/null$)(?!a/))', patch_text)
    sections = [section for section in sections if section]
    if not sections:
        return None
    normalized_sections = []
    for section in sections:
        paths = re.match(r'\A--- (?P<path>[\w.-]+(?:/[\w.-]+)*)\n\+\+\+ (?P=path)\n', section, re.ASCII)
        if paths is None or {'.', '..'}.intersection(paths['path'].split('/')):
            return None
        normalized_hunks = _normalize_hunks(section[paths.end():].rstrip('\n'))
        if normalized_hunks is None:
            return None
        path = paths['path']
        normalized_sections.append(f'--- a/{path}\n+++ b/{path}\n{normalized_hunks}')
    return '\n'.join(normalized_sections)


def normalize_prefixed_diff(patch_text):
    """Normalize malformed hunk counts on a single-file a/b prefixed unified diff."""
    paths = re.match(r'\A--- a/(?P<path>[\w.-]+(?:/[\w.-]+)*)\n\+\+\+ b/(?P=path)\n', patch_text, re.ASCII)
    if paths is None or {'.', '..'}.intersection(paths['path'].split('/')):
        return None
    normalized_hunks = _normalize_hunks(patch_text[paths.end():])
    if normalized_hunks is None:
        return None
    path = paths['path']
    return f'--- a/{path}\n+++ b/{path}\n{normalized_hunks}'


def touches_protected_test_harness(diff):
    """Return True if a diff modifies test files or pytest/tox harness configuration."""
    paths = []
    for line in diff.splitlines():
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                paths.extend((parts[2], parts[3]))
        elif line.startswith(('--- ', '+++ ')):
            candidate = line[4:].split('\t', 1)[0].strip()
            if candidate and candidate != '/dev/null':
                paths.append(candidate)
        elif line.startswith(('rename from ', 'rename to ', 'copy from ', 'copy to ')):
            candidate = line.split(' ', 2)[2].strip()
            if candidate:
                paths.append(candidate)
    for raw_path in paths:
        cleaned = raw_path.strip('"')
        if cleaned.startswith(('a/', 'b/')):
            cleaned = cleaned[2:]
        cleaned = cleaned.lstrip('/')
        while cleaned.startswith('./'):
            cleaned = cleaned[2:]
        parts = [part for part in cleaned.split('/') if part]
        if not parts:
            continue
        name = parts[-1].lower()
        dirs = [part.lower() for part in parts[:-1]]
        if name in {'conftest.py', 'pytest.ini', 'tox.ini'}:
            return True
        if 'tests' in dirs:
            return True
        if (name.startswith('test_') and name.endswith('.py')) or name.endswith('_test.py'):
            return True
    return False


def diff_text(completion):
    normalized = completion.replace('\r\n', '\n').replace('\r', '\n')
    patch_text = normalized.strip()
    if not patch_text:
        return ''
    fenced = re.fullmatch(r'```(?:diff|patch)?\n(.*)\n```', patch_text, re.DOTALL)
    if fenced:
        patch_text = fenced[1]
    elif not patch_text.startswith(('diff --git ', '--- ')):
        # Allow a single fenced diff/patch block wrapped in brief model prose.
        blocks = re.findall(r'^```(?:diff|patch)\n(.*?)\n```[ \t]*$', patch_text, re.DOTALL | re.MULTILINE)
        if len(blocks) == 1 and len(re.findall(r'^```', patch_text, re.MULTILINE)) == 2:
            patch_text = blocks[0]
        else:
            patch_text = normalized.strip('\n')
    else:
        # A unified diff can end with a single-space context line.
        patch_text = normalized.strip('\n')
    if re.search(r'^```', patch_text, re.MULTILINE):
        return None
    prefixed = patch_text.startswith('--- a/') and patch_text.partition('\n')[2].startswith(
        ('+++ b/', '+++ /dev/null\n'),
    )
    if prefixed:
        normalized_prefixed = normalize_prefixed_diff(patch_text)
        if normalized_prefixed is not None:
            patch_text = normalized_prefixed
    elif not patch_text.startswith(('diff --git ', '--- /dev/null\n')):
        patch_text = normalize_plain_diff(patch_text)
        if patch_text is None:
            return None
    patch_text += '\n'
    patch_bytes = patch_text.encode('utf-8')
    if len(patch_bytes) > MAX_PATCH_BYTES or b'\0' in patch_bytes:
        return None
    return patch_text


async def replay_locked(manager, config, record, task, diff, cached, diagnostic=None):
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness import verification

    if snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, cached) != record['snapshot_inputs']:
        raise ValueError(f"{task.instance_id}: snapshot files differ from the admission record")
    archive, base, overlay = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    extract = verification.extract_snapshot
    execute = verification.sandbox_exec
    evidence = {'apply': None, 'tests': None, 'candidate_error': False, 'junit_error': None}

    def check_checkout(docker, sandbox_id, *args, **kwargs):
        extract(docker, sandbox_id, *args, **kwargs)
        checkout = docker.exec(sandbox_id, 'git rev-parse HEAD HEAD^{tree}')
        expected = [record['snapshot_head'], record['snapshot_tree']]
        if checkout.exit_code != 0 or checkout.stdout.splitlines() != expected:
            raise verification.ContainerSetupError('Jailed checkout differs from its admission record')
        if diff:
            with TemporaryDirectory(prefix='grpo-apply-') as directory:
                path = Path(directory) / 'candidate.diff'
                path.write_text(diff, encoding='utf-8')
                docker.copy_to(sandbox_id, path, '/tmp/')
                try:
                    applied = docker.exec(sandbox_id, 'git apply --check -- /tmp/candidate.diff')
                finally:
                    try:
                        docker.exec(sandbox_id, 'rm -f /tmp/candidate.diff')
                    except Exception:
                        pass
            if applied.exit_code != 0:
                if not applied.timed_out and applied.exit_code in (1, 128):
                    evidence['apply'] = False
                raise verification.ContainerSetupError('Jailed candidate did not pass strict apply')

    async def capture_pytest(docker, sandbox_id, command, **kwargs):
        report = re.search(r'--junitxml=(/tmp/_swegemma_junit_[a-f0-9]+\.xml)', command)
        if report is None:
            return await execute(docker, sandbox_id, command, **kwargs)
        origin = f'from importlib.util import find_spec; print(find_spec({task.repo_name!r}).origin)'
        probe = await execute(docker, sandbox_id, f'python3 -s -c {shlex.quote(origin)}', timeout=20)
        if probe.exit_code != 0 or not probe.stdout.strip().startswith('/workspace/'):
            evidence['candidate_error'] = not probe.timed_out and probe.exit_code in (0, 1)
            raise verification.ContainerSetupError('Verifier package did not import from the clean checkout')
        result = await execute(docker, sandbox_id, command, **kwargs)
        if result.exit_code in (0, 1, 2) and not result.timed_out:
            with TemporaryDirectory(prefix='grpo-report-') as directory:
                captured = Path(directory) / 'junit.xml'
                try:
                    docker.copy_from(sandbox_id, report[1], captured)
                    if captured.stat().st_size <= 16 * 1024 * 1024:
                        evidence['tests'] = testcase_statuses(captured)
                except (FileNotFoundError, ValueError, ElementTree.ParseError, OSError) as err:
                    evidence['junit_error'] = f'{type(err).__name__}: {err}'
            if result.exit_code == 2:
                if not evidence['tests'] or report_counts(evidence['tests'])['errors'] > 0:
                    evidence['candidate_error'] = True
            elif evidence['tests'] and result.exit_code == 1:
                evidence['candidate_error'] = bool(report_counts(evidence['tests'])['errors'])
        return result

    try:
        with (
            patch.object(verification, 'extract_snapshot', check_checkout),
            patch.object(verification, 'sandbox_exec', capture_pytest),
        ):
            result = await verification.verify_task(
                manager, config, task, archive, base_snapshot_path=base,
                patch_path=overlay, agent_patch=diff,
            )
    except verification.ContainerSetupError as error:
        if diagnostic is not None:
            diagnostic.update(error=str(error), candidate_error=evidence['candidate_error'], timed_out=False)
        return reward('apply_fail' if evidence['apply'] is False else 'runner_error')
    except (TimeoutError, OSError, subprocess.SubprocessError) as error:
        if diagnostic is not None:
            diagnostic.update(
                error=f'{type(error).__name__}: {error}',
                candidate_error=evidence['candidate_error'],
                timed_out=isinstance(error, (TimeoutError, subprocess.TimeoutExpired)),
            )
        return reward('runner_error')
    outcome = classify_replay(record, result, evidence['tests'])
    if diagnostic is not None:
        tests = evidence['tests']
        diagnostic['junit_counts'] = report_counts(tests) if tests else None
        if outcome['label'] == 'runner_error' or (diff and outcome['label'] != 'solved'):
            diagnostic.update(exit_code=result.test_exit_code, error=result.error,
                              candidate_error=evidence['candidate_error'],
                              junit_error=evidence['junit_error'],
                              report=diagnostic['junit_counts'],
                              test_output=result.test_output[-2000:])
    return outcome


async def score_patch(
    manager,
    config,
    record,
    task,
    completion,
    cached,
    diagnostic=None,
    *,
    use_shaped_reward=False,
    base_junit_counts=None,
):
    if any(record[key] != getattr(task, key) for key in TASK_KEYS) or task.patch:
        raise ValueError('The reward scorer requires a matching training task without a reference fix')

    def finalize(verdict, junit_counts=None):
        if not use_shaped_reward:
            return verdict
        if verdict.get('reason') == 'candidate_test_error':
            return {'label': 'assertion_fail', 'reward': 0.0, 'binary_reward': 0, 'reason': 'candidate_test_error'}
        shaped = shaped_reward(verdict['label'], junit_counts=junit_counts, base_junit_counts=base_junit_counts)
        if 'reason' in verdict:
            shaped['reason'] = verdict['reason']
        if junit_counts is not None:
            shaped['junit_counts'] = junit_counts
        return shaped

    diff = diff_text(completion)
    if diff == '':
        return finalize(reward('empty'))
    if diff is None:
        return finalize(reward('apply_fail'))
    if touches_protected_test_harness(diff):
        return finalize(reward('apply_fail') | {'reason': 'protected_test_file'})
    from swegemma.harness.verification import extract_test_files_from_patch, strip_protected_files_from_patch

    protected = task.test_files or extract_test_files_from_patch(task.test_patch)
    effective = strip_protected_files_from_patch(diff, extra_protected_paths=protected)
    if effective.strip() != diff.strip():
        return finalize(reward('apply_fail'))
    capture = {} if diagnostic is None else diagnostic
    verdict = await replay_locked(manager, config, record, task, diff, cached, capture)
    if verdict['label'] == 'runner_error' and capture.get('candidate_error'):
        # A fresh negative control makes a candidate import or collection error a valid zero.
        base = await replay_locked(manager, config, record, task, '', cached)
        if base == reward('assertion_fail'):
            return finalize(reward('assertion_fail') | {'reason': 'candidate_test_error'})
    return finalize(verdict, capture.get('junit_counts'))


def prepare_replay(data, output, records, catalog_sha, splits):
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, load_tasks

    path = data / 'tasks.jsonl'
    if sha256(path.read_bytes()).hexdigest() != catalog_sha:
        raise ValueError('Unexpected reward task catalog')
    catalog = {task.instance_id: task for task in load_tasks(path)}
    validate_split(records, *splits, (vars(task) for task in catalog.values()))
    config = EvalConfig(
        tasks_path=path, snapshots_dir=data / 'snapshots', results_dir=output,
        submission_dir=data / 'sample_submission', models=ModelRegistry(), sandbox='subprocess',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    return config, {record['instance_id']: catalog[record['instance_id']] for record in records}


def repo_manager(data, repo, wheel_lock, managers):
    from jail_runtime import stage_runtime
    from jail_manager import SubprocessManager as JailedSubprocessManager

    if repo not in managers:
        runtime = data / f'jail-{len(managers)}'
        extras = ('python-multipart',) if repo == 'fastapi/fastapi' else ()
        stage_runtime(runtime, None, wheel_lock.get(repo, {}), extra_packages=extras)
        managers[repo] = JailedSubprocessManager(runtime, timeout_seconds=60)
    return managers[repo]


def make_prompt(manager, config, record, task, cached, sources=None):
    from grpo_pilot import source_prompt
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness.container_setup import extract_snapshot

    if snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, cached) != record['snapshot_inputs']:
        raise ValueError(f'{task.instance_id}: changed training snapshot')
    snapshot, base, overlay = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    sandbox = manager.start()
    try:
        extract_snapshot(manager, sandbox, snapshot, base_snapshot_path=base, patch_path=overlay)
        head = manager.exec(sandbox, 'git rev-parse HEAD HEAD^{tree}')
        if head.exit_code or head.stdout.splitlines() != [record['snapshot_head'], record['snapshot_tree']]:
            raise ValueError(f'{task.instance_id}: unexpected checkout for prompt excerpts')

        def read_source(filename):
            source = manager.exec(sandbox, f'cat -- {shlex.quote(filename)}')
            if source.exit_code:
                return None
            if sources is not None:
                sources[filename] = source.stdout
            return source.stdout

        return source_prompt(task.instance_id, task.problem_statement, read_source)
    finally:
        manager.stop(sandbox)


def install_pilot_wheels(input_root, wheel_source, files):
    owner, slug, _ = wheel_source.split('/')
    roots = (input_root / 'datasets' / owner / slug, input_root / slug)
    mounted = next(path for path in roots if path.is_dir())
    for name, expected in files.items():
        with (mounted / name).open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected training wheel: {name}')
    subprocess.run(
        [sys.executable, '-m', 'pip', '--isolated', 'install', '--no-index',
         '--disable-pip-version-check', *[str(mounted / name) for name in files]],
        check=True, timeout=180,
    )


def verify_model_mount(mount, *, strict_hashes=False):
    checkpoint = Path(mount['mount'])
    if not checkpoint.is_dir():
        raise ValueError(f'Model checkpoint directory not found: {checkpoint}')
    if not (checkpoint / 'config.json').is_file():
        raise ValueError(f'Model checkpoint is missing config.json: {checkpoint}')
    if strict_hashes:
        for filename, evidence in mount.get('files', {}).items():
            with (checkpoint / filename).open('rb') as source:
                if file_digest(source, 'sha256').hexdigest() != evidence['sha256']:
                    raise ValueError(f'Model metadata differs from its CPU mount check: {filename}')
    index_path = checkpoint / 'model.safetensors.index.json'
    if index_path.is_file() and mount.get('weight_shards'):
        index = json.loads(index_path.read_bytes())
        if strict_hashes and set(index['weight_map'].values()) != set(mount['weight_shards']):
            raise ValueError('Mounted model index differs from the checked weight shards')
        for filename, size in mount['weight_shards'].items():
            if not re.fullmatch(r'model-\d+-of-\d+\.safetensors', filename) or not (checkpoint / filename).is_file():
                raise ValueError(f'Missing mounted model shard: {filename}')
            if strict_hashes and (checkpoint / filename).stat().st_size != size:
                raise ValueError('A mounted model shard differs from its CPU inventory')
    return checkpoint


def package_grpo_submission(sample_submission_dir, adapter_dir, destination_zip):
    """Build and validate /kaggle/working/submission.zip bundling the trained GRPO LoRA adapter."""
    from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
    from adk_submission import validate_directory
    from swegemma.config import build_submission_limits

    adapter_name = 'grpo_lora'
    base_files = (
        'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml',
        'prompts/analyzer.md', 'prompts/system.md', 'sub_agents/code_analyzer.yaml',
    )
    prompt_addendum = (
        '\n## Time & Context Discipline (Critical)\n'
        '- **Make your first source edit by tool call 6** once you locate the failing symbol or file. '
        'Do not keep reading additional files after you have a concrete hypothesis.\n'
        '- **Avoid giant file dumps**: read focused line ranges around the target symbol rather than '
        'whole multi-thousand-line files so the conversation stays well inside the 32K context window.\n'
        '- **Verify once and submit immediately**: run one targeted pytest/unittest command on the '
        'modified behavior. If it passes—or if you are past tool call 14 with a clean source edit—'
        'call `submit_patch` immediately instead of letting the 3-minute session timeout discard your final check.\n'
    )
    raw_cfg = json.loads((adapter_dir / 'adapter_config.json').read_bytes())
    serving_cfg = {
        'r': int(raw_cfg['r']),
        'lora_alpha': int(raw_cfg['lora_alpha']),
        'lora_dropout': float(raw_cfg.get('lora_dropout', 0.0)),
        'bias': raw_cfg.get('bias', 'none'),
        'peft_type': raw_cfg.get('peft_type', 'LORA'),
        'task_type': raw_cfg.get('task_type', 'CAUSAL_LM'),
        'target_modules': ['q_proj', 'o_proj'],
        'inference_mode': True,
        'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct',
    }
    with TemporaryDirectory(prefix='grpo-submission-stage-') as stage_tmp:
        stage = Path(stage_tmp) / 'agent'
        stage.mkdir(parents=True, exist_ok=True)
        for rel in base_files:
            src = sample_submission_dir / rel
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = src.read_bytes()
            if rel in ('agent.yaml', 'sub_agents/code_analyzer.yaml'):
                data, _ = re.subn(rb'^adapter:[^\n]*\n', b'', data, flags=re.MULTILINE)
            if rel == 'agent.yaml':
                data = data.rstrip(b'\n') + f'\nadapter: {adapter_name}\n'.encode('utf-8')
            elif rel == 'configs/sampling.yaml':
                text = data.decode('utf-8')
                text = re.sub(r'^max_output_tokens:\s*\d+', 'max_output_tokens: 8192', text, count=1, flags=re.MULTILINE)
                text = re.sub(r'^(\s+thinking_budget:\s*)\d+', r'\g<1>2048', text, count=1, flags=re.MULTILINE)
                data = (text.rstrip('\n') + '\nseed: 20261125\n').encode('utf-8')
            elif rel == 'eval_config.yaml':
                data = (
                    'evaluation:\n'
                    '  timeout_seconds: 60\n'
                    '  max_tool_calls: 20\n'
                    '  max_time_minutes: 4\n'
                    '  max_turns: 50\n'
                ).encode('utf-8')
            elif rel == 'prompts/system.md':
                data = (data.decode('utf-8').rstrip() + '\n' + prompt_addendum).encode('utf-8')
            dst.write_bytes(data)

        dst_adapter = stage / 'adapters' / adapter_name
        dst_adapter.mkdir(parents=True, exist_ok=True)
        (dst_adapter / 'adapter_config.json').write_text(json.dumps(serving_cfg, indent=2) + '\n', encoding='utf-8')
        shutil.copyfile(adapter_dir / 'adapter_model.safetensors', dst_adapter / 'adapter_model.safetensors')

        limits, _ = build_submission_limits()
        validate_directory(stage, limits=limits)

        all_files = [*base_files, f'adapters/{adapter_name}/adapter_config.json', f'adapters/{adapter_name}/adapter_model.safetensors']
        destination_zip = Path(destination_zip)
        destination_zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination_zip, 'w') as zf:
            for rel in all_files:
                entry = ZipInfo(rel)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                zf.writestr(entry, (stage / rel).read_bytes(), compress_type=ZIP_DEFLATED)

    with destination_zip.open('rb') as fh:
        digest = file_digest(fh, 'sha256').hexdigest()
    return {'submission_zip': str(destination_zip), 'sha256': digest, 'size_bytes': destination_zip.stat().st_size}


async def train_verified(data, output, records, mount, *, allow_prompt_updates=True):
    from grpo_pilot import run_pilot

    config, catalog = prepare_replay(data, output, records, CATALOG_SHA, (SCREENING, HOLDOUT))
    checkpoint = verify_model_mount(mount)
    cached, managers, prompts = {}, {}, {}
    by_id = {record['instance_id']: record for record in records}
    scoring_tasks = {issue: replace(task, patch='', hints_text='', problem_statement='')
                     for issue, task in catalog.items()}
    try:
        for issue, record in by_id.items():
            task = catalog[issue]
            manager = repo_manager(data, task.repo, REPO_WHEELS, managers)
            prompt = make_prompt(manager, config, record, task, cached)
            if not allow_prompt_updates and sha256(prompt.encode()).hexdigest() != record.get('prompt_sha256'):
                raise ValueError(f'{issue}: training prompt differs from the reward smoke')
            prompts[issue] = prompt

        async def score(issue, candidate):
            record = by_id[issue]
            task = scoring_tasks[issue]
            return await score_patch(
                managers[task.repo], config, record, task, candidate, cached,
                use_shaped_reward=SHAPED_GRPO,
                base_junit_counts=record.get('base_junit'),
            )

        evidence = await run_pilot(
            checkpoint, mount['reference'], prompts, score, output / 'training',
            group_kwargs=GRPO_GROUP_KWARGS,
        )
        submission_info = None
        if evidence['status'] == 'trained':
            submission_info = package_grpo_submission(
                data / 'sample_submission',
                output / 'training' / 'adapter',
                output.parent / 'submission.zip',
            )
            (output / 'grpo-submission.json').write_text(json.dumps(submission_info, indent=2) + '\n')
        print(json.dumps({
            'grpo_pilot_status': evidence['status'],
            'mixed_issues': evidence.get('mixed_issues', []),
            'exported_adapter_sha256': evidence.get('exported_adapter_sha256'),
            'submission': submission_info,
        }), flush=True)
    finally:
        for manager in managers.values():
            manager.cleanup_all()

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
install_harness()
install_pilot_wheels(INPUT, 'aakashv100/gemma-verifier-grpo-wheels/1', {'transformers-5.5.4-py3-none-any.whl': '0bd6281b82966fe5a7a16f553ea517a9db1dee6284d7cb224dfd88fc0dd1c167', 'bitsandbytes-0.49.2-py3-none-manylinux_2_24_x86_64.whl': '54b771f06e1a3c73af5c7f16ccf0fc23a846052813d4b008d10cb6e017dd1c8c'})

jail_modules = Path(mkdtemp(prefix='screening-jail-modules-'))
for filename, module in {'jail_exec.py': '"""Run one agent shell command in a prepared, private task root."""\n\nimport ctypes\nimport errno\nimport os\nfrom pathlib import Path\nimport resource\nimport signal\nimport subprocess\nimport sys\nimport tempfile\n\nCAPTURE_LIMIT = 16 * 1024 * 1024\nCOMMAND_FILE_LIMIT = 256 * 1024 * 1024\nSNAPSHOT_FILE_LIMIT = 512 * 1024 * 1024\n\n\ndef run_in_root(launcher, root, uid, command, timeout, *, file_limit=COMMAND_FILE_LIMIT):\n    argv = [sys.executable, \'-I\', str(launcher), str(root), str(uid), str(file_limit), command]\n    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:\n        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,\n                              env={}, start_new_session=True) as process:\n            try:\n                exit_code = process.wait(timeout=timeout)\n            finally:\n                try:\n                    os.killpg(process.pid, signal.SIGKILL)\n                except ProcessLookupError:\n                    pass\n        stdout.seek(0)\n        stderr.seek(0)\n        output, errors = stdout.read(CAPTURE_LIMIT + 1), stderr.read(CAPTURE_LIMIT + 1)\n        if max(len(output), len(errors)) > CAPTURE_LIMIT:\n            return subprocess.CompletedProcess(argv, 125, \'\', \'Sandbox command exceeded the capture limit\')\n        return subprocess.CompletedProcess(\n            argv, exit_code, output.decode(errors=\'replace\'), errors.decode(errors=\'replace\'),\n        )\n\n\ndef restrict_process():\n    libc = ctypes.CDLL(None, use_errno=True)\n    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS\n        error = ctypes.get_errno()\n        raise OSError(error, os.strerror(error))\n\n    seccomp = ctypes.CDLL(\'libseccomp.so.2\')\n    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]\n    seccomp.seccomp_init.restype = ctypes.c_void_p\n    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]\n    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]\n    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]\n    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]\n    filters = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW\n    if not filters:\n        raise RuntimeError(\'Could not initialize command restrictions\')\n    try:\n        # The harness owns the command process group. Tool code needs no host network.\n        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO\n        for name in (b\'socket\', b\'connect\', b\'io_uring_setup\', b\'setpgid\', b\'setsid\'):\n            syscall = seccomp.seccomp_syscall_resolve_name(name)\n            if syscall < 0 or seccomp.seccomp_rule_add(filters, deny, syscall, 0) != 0:\n                raise RuntimeError(f\'Could not install command restriction for {name.decode()}\')\n        if seccomp.seccomp_load(filters) != 0:\n            raise RuntimeError(\'Could not enforce command restrictions\')\n    finally:\n        seccomp.seccomp_release(filters)\n\n\ndef exec_in_root(root, uid, file_limit, command):\n    root = root.resolve(strict=True)\n    if (uid < 60000 or uid > 64999 or root == Path(\'/\') or not (root / \'workspace\').is_dir()\n            or (root / \'proc\').exists()):\n        raise ValueError(\'Expected a task root with a workspace and no proc filesystem\')\n    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))\n    for entry in os.listdir(\'/proc/self/fd\'):\n        descriptor = int(entry)\n        if descriptor > 2:\n            try:\n                os.close(descriptor)\n            except OSError as error:\n                if error.errno != errno.EBADF:\n                    raise\n    restrict_process()\n    os.chroot(root)\n    os.chdir(\'/workspace\')\n    os.setgroups([])\n    os.setresgid(uid, uid, uid)\n    os.setresuid(uid, uid, uid)\n    environment = {\n        \'HOME\': \'/workspace\',\n        \'PATH\': \'/venv/bin:/usr/local/bin:/usr/bin:/bin\',\n        \'TMPDIR\': \'/tmp\',\n        \'VIRTUAL_ENV\': \'/venv\',\n        \'LANG\': \'C.UTF-8\',\n        \'PYTHONPATH\': \'/workspace/src:/workspace\',\n        \'PYTHONNOUSERSITE\': \'1\',\n        \'GIT_CONFIG_NOSYSTEM\': \'1\',\n        \'GIT_CONFIG_GLOBAL\': \'/tmp/gitconfig\',\n    }\n    os.execve(\'/bin/bash\', [\'bash\', \'--noprofile\', \'--norc\', \'-c\', command], environment)\n\n\nif __name__ == \'__main__\':\n    jail_root, sandbox_uid, file_limit, shell_command = sys.argv[1:]\n    exec_in_root(Path(jail_root), int(sandbox_uid), int(file_limit), shell_command)\n', 'jail_manager.py': '"""Competition-attached generation sandbox for the pinned Kaggle harness."""\n\nfrom contextlib import contextmanager\nfrom itertools import count\nimport os\nfrom pathlib import Path, PurePosixPath\nimport shlex\nimport shutil\nimport stat\nimport subprocess\nimport tempfile\nimport threading\nimport time\nfrom uuid import uuid4\n\nfrom swegemma import SwegemmaContext\nfrom swegemma.harness.container_setup import ContainerSetupError\nfrom swegemma.sandbox.base import ExecResult\n\nimport jail_exec\n\n\n@contextmanager\ndef workspace_entry(root, target):\n    path = PurePosixPath(target)\n    parts = path.parts\n    if not path.is_absolute() or len(parts) < 2 or parts[1] not in {\'workspace\', \'tmp\'} or \'..\' in parts:\n        raise ValueError(\'File transfer requires a workspace or scratch file\')\n    directory = path.parent if len(parts) > 2 else path\n    descriptors = [os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)]\n    try:\n        for part in directory.parts[1:]:\n            descriptors.append(os.open(\n                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptors[-1],\n            ))\n        yield descriptors[-1], path.name if len(parts) > 2 else \'\'\n    finally:\n        for descriptor in reversed(descriptors):\n            os.close(descriptor)\n\n\ndef regular_file(info):\n    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:\n        raise ValueError(\'File transfer requires an ordinary unlinked file\')\n\n\nclass SubprocessManager:\n    # Keep the pinned harness\'s subprocess setup branch, which uses pre-staged dependencies.\n    def __init__(self, runtime, *, timeout_seconds=60):\n        self.runtime = Path(runtime).resolve(strict=True)\n        self.timeout_seconds = timeout_seconds\n        self._sessions = {}\n        self._uids = count(60000)\n        self._lock = threading.RLock()\n\n    def start(self):\n        with self._lock:\n            uid = next(self._uids)\n            if uid > 64999:\n                raise ContainerSetupError(\'Task identity range exhausted\')\n            root = Path(tempfile.mkdtemp(prefix=\'swegemma-jail-\', dir=self.runtime.parent))\n            sandbox_id = uuid4().hex\n            try:\n                shutil.copytree(self.runtime, root, symlinks=True, copy_function=os.link, dirs_exist_ok=True)\n                root.chmod(0o755)\n                for name in (\'workspace\', \'tmp\'):\n                    directory = root / name\n                    directory.mkdir(mode=0o700)\n                    os.chown(directory, uid, uid)\n                settings = root / \'tmp/gitconfig\'\n                settings.write_text(\'[user]\\n\\tname = Gemma Sandbox\\n\\temail = sandbox@example.invalid\\n\')\n                os.chown(settings, uid, uid)\n                self._sessions[sandbox_id] = (root, uid)\n                probe = self.exec(sandbox_id, \'test -w /workspace && test ! -e /kaggle && test ! -e /proc\')\n                if probe.exit_code != 0:\n                    raise ContainerSetupError(f\'Task jail failed startup: {probe.stderr}\')\n                return sandbox_id\n            except Exception:\n                self._sessions.pop(sandbox_id, None)\n                shutil.rmtree(root, ignore_errors=True)\n                raise\n\n    def stop(self, sandbox_id):\n        with self._lock:\n            root, _ = self._sessions.pop(sandbox_id)\n            shutil.rmtree(root)\n\n    def cleanup_all(self):\n        errors = []\n        with self._lock:\n            for sandbox_id in list(self._sessions):\n                try:\n                    self.stop(sandbox_id)\n                except Exception as error:\n                    errors.append(f\'{sandbox_id}: {type(error).__name__}: {error}\')\n        if errors:\n            raise RuntimeError(\'Failed to clean up sandbox(es): \' + \'; \'.join(errors))\n\n    def exec(self, sandbox_id, command, *, timeout=None):\n        return self._exec(sandbox_id, command, timeout, file_limit=jail_exec.COMMAND_FILE_LIMIT)\n\n    def _exec(self, sandbox_id, command, timeout, *, file_limit):\n        with self._lock:\n            root, uid = self._sessions[sandbox_id]\n            started = time.monotonic()\n            try:\n                result = jail_exec.run_in_root(\n                    Path(jail_exec.__file__), root, uid, command,\n                    timeout=self.timeout_seconds if timeout is None else timeout,\n                    file_limit=file_limit,\n                )\n            except subprocess.TimeoutExpired:\n                return ExecResult(exit_code=124, timed_out=True, duration_seconds=time.monotonic() - started)\n            return ExecResult(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,\n                              duration_seconds=time.monotonic() - started)\n\n    def extract_archive_to_container(self, sandbox_id, source, target):\n        # The pinned harness calls this host-side hook only for a staged checkout.\n        source = Path(source).resolve(strict=True)\n        if (target != \'/workspace\' or not source.is_relative_to(self.runtime.parent / \'snapshots\')\n                or not source.name.endswith((\'.tgz\', \'.tar.gz\')) or not source.is_file()):\n            raise ContainerSetupError(\'Snapshot extraction requires a staged checkout archive\')\n        with self._lock:\n            self.copy_to(sandbox_id, source, \'/tmp\')\n            archive = shlex.quote(f\'/tmp/{source.name}\')\n            result = self._exec(\n                sandbox_id, f\'tar --no-same-owner -xzf {archive} -C /workspace && rm -f {archive}\',\n                None, file_limit=jail_exec.SNAPSHOT_FILE_LIMIT,\n            )\n            if result.exit_code != 0:\n                raise ContainerSetupError(f\'Failed to extract snapshot {source.name}: {result.stderr or result.stdout}\')\n            return True\n\n    def copy_to(self, sandbox_id, source, target):\n        source = Path(source)\n        with self._lock:\n            root, uid = self._sessions[sandbox_id]\n            target = str(target)\n            if target.endswith(\'/\') or target in (\'/workspace\', \'/tmp\'):\n                target = str(PurePosixPath(target) / source.name)\n            with workspace_entry(root, target) as (directory, name):\n                mode = 0o600\n                try:\n                    current = os.stat(name, dir_fd=directory, follow_symlinks=False)\n                except FileNotFoundError:\n                    pass\n                else:\n                    regular_file(current)\n                    mode = stat.S_IMODE(current.st_mode) & 0o777\n                staged = f\'.swegemma-{uuid4().hex}\'\n                descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,\n                                     0o600, dir_fd=directory)\n                try:\n                    with os.fdopen(descriptor, \'wb\') as destination, source.open(\'rb\') as incoming:\n                        shutil.copyfileobj(incoming, destination)\n                        os.fchown(destination.fileno(), uid, uid)\n                        os.fchmod(destination.fileno(), mode)\n                    os.replace(staged, name, src_dir_fd=directory, dst_dir_fd=directory)\n                finally:\n                    try:\n                        os.unlink(staged, dir_fd=directory)\n                    except FileNotFoundError:\n                        pass\n\n    def copy_from(self, sandbox_id, source, target):\n        with self._lock:\n            root, _ = self._sessions[sandbox_id]\n            with workspace_entry(root, source) as (directory, name):\n                descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)\n                with os.fdopen(descriptor, \'rb\') as incoming:\n                    regular_file(os.fstat(incoming.fileno()))\n                    with Path(target).open(\'wb\') as destination:\n                        shutil.copyfileobj(incoming, destination)\n\n\nclass JailContext(SwegemmaContext):\n    def create_tools(self):\n        state = self.docker.exec(\n            self.container_id,\n            \'set -e; tag=$(git rev-parse --verify _swegemma_baseline); \'\n            \'head=$(git rev-parse HEAD); status=$(git status --porcelain); \'\n            \'test "$tag" = "$head" && test -z "$status"\',\n        )\n        if state.exit_code != 0:\n            raise ContainerSetupError(\'Jailed generation requires a clean, tagged baseline\')\n        return super().create_tools()\n', 'jail_runtime.py': '"""Stage the read-only shell, Python runtime and public dependencies for task roots."""\n\nfrom collections import deque\nfrom hashlib import file_digest, sha256\nfrom importlib.metadata import distribution\nfrom importlib.util import find_spec\nimport os\nfrom pathlib import Path\nimport shutil\nimport stat\nimport subprocess\nimport sys\nimport sysconfig\nfrom tempfile import TemporaryDirectory\nfrom zipfile import ZipFile\n\nfrom packaging.requirements import Requirement\nfrom packaging.utils import canonicalize_name\n\n\ndef extract_inputs(inputs_ref, inputs_sha, destination):\n    source = Path(\'/kaggle/input\')\n    catalog = source / \'competitions/gemma-4-developer-agent/tasks.jsonl\'\n    if not catalog.is_file():\n        raise RuntimeError(\'The generation notebook must be attached to the competition\')\n    owner, slug, _ = inputs_ref.split(\'/\')\n    mounts = (source / \'notebooks\' / owner / slug, source / slug)\n    bundle = next(path / \'generation-inputs.zip\' for path in mounts if (path / \'generation-inputs.zip\').is_file())\n    with bundle.open(\'rb\') as descriptor:\n        if file_digest(descriptor, \'sha256\').hexdigest() != inputs_sha:\n            raise RuntimeError(\'Generation-only bundle checksum differs from its frozen version\')\n    with ZipFile(bundle) as archive:\n        archive.extractall(destination)\n\n\ndef stage_binary(root, executable):\n    paths = {Path(executable)}\n    with Path(executable).open(\'rb\') as binary:\n        first_line = binary.readline(128)\n    shell_script = first_line.startswith(b\'#!\') and first_line[2:].strip() == b\'/bin/sh\'\n    linked = \'\' if shell_script else subprocess.check_output([\'ldd\', executable], text=True, timeout=10)\n    if \'not found\' in linked:\n        raise RuntimeError(f\'Missing shared library for {executable}\')\n    for line in linked.splitlines():\n        paths.update(Path(value) for value in line.split() if value.startswith(\'/\'))\n    for path in paths:\n        destination = root / path.relative_to(\'/\')\n        destination.parent.mkdir(parents=True, exist_ok=True)\n        shutil.copyfile(path, destination)\n        destination.chmod(0o755)\n\n\ndef stage_packages(root, names):\n    pending = deque(names)\n    staged = {}\n    while pending:\n        name = canonicalize_name(pending.popleft())\n        if name in staged:\n            continue\n        package = distribution(name)\n        files = package.files\n        if files is None:\n            raise RuntimeError(f\'No installation inventory for {name}\')\n        for member in files:\n            if \'..\' in member.parts or member.suffix in {\'.pth\', \'.pyc\'} or member.name == \'sitecustomize.py\':\n                continue\n            source = Path(package.locate_file(member))\n            if not source.is_relative_to(\'/usr\') or not source.resolve().is_relative_to(\'/usr\'):\n                raise RuntimeError(f\'Package file outside the trusted system runtime: {name}\')\n            if not source.is_file():\n                continue\n            if \'.so\' in source.name:\n                # Preserve package-private dynamic-library paths and populate system dependencies.\n                stage_binary(root, str(source))\n            else:\n                destination = root / source.relative_to(\'/\')\n                destination.parent.mkdir(parents=True, exist_ok=True)\n                shutil.copyfile(source, destination)\n        staged[name] = package.version\n        for dependency in map(Requirement, package.requires or ()):\n            if dependency.marker is None or dependency.marker.evaluate({\'extra\': \'\'}):\n                pending.append(dependency.name)\n    return staged\n\n\ndef stage_test_wheels(root, wheel_hashes):\n    if not wheel_hashes:\n        return\n    source = Path(\'/kaggle/input\')\n    slug = \'gemma-verifier-replay-inputs\'\n    mounts = (source / \'datasets/aakashv100\' / slug, source / slug)\n    mounted = next(path for path in mounts if path.is_dir())\n    with TemporaryDirectory(prefix=\'verified-public-wheels-\') as directory:\n        destination = Path(directory)\n        bundle = mounted / \'replay-inputs.zip\'\n        picks = []\n        for name, expected in wheel_hashes.items():\n            if bundle.is_file():\n                with ZipFile(bundle) as archive:\n                    payload = archive.read(\'wheels/\' + name)\n            else:\n                payload = (mounted / \'wheels\' / name).read_bytes()\n            if sha256(payload).hexdigest() != expected:\n                raise RuntimeError(f\'Public test dependency checksum mismatch: {name}\')\n            saved = destination / name\n            saved.write_bytes(payload)\n            picks.append(str(saved))\n        site = root / Path(sysconfig.get_path(\'purelib\')).relative_to(\'/\')\n        subprocess.run(\n            [sys.executable, \'-m\', \'pip\', \'--isolated\', \'install\', \'--no-index\', \'--no-deps\',\n             \'--no-compile\', \'--target\', str(site), *picks],\n            check=True, timeout=90,\n        )\n\n\ndef runtime_fingerprint(runtime):\n    digest = sha256()\n    for path in sorted(runtime.rglob(\'*\')):\n        relative = path.relative_to(runtime)\n        if relative.parts[0] == \'wheels\':\n            continue\n        info = path.lstat()\n        digest.update(f\'{relative}\\0{info.st_mode}\\0{info.st_uid}\\0\'.encode())\n        if path.is_symlink():\n            digest.update(str(path.readlink()).encode() + b\'\\0\')\n        elif path.is_file():\n            with path.open(\'rb\') as source:\n                digest.update(file_digest(source, \'sha256\').digest())\n    return digest.hexdigest()\n\n\ndef seal_runtime(root):\n    for path in (root, *root.rglob(\'*\')):\n        info = path.lstat()\n        if info.st_uid != 0:\n            raise RuntimeError(f\'Runtime path is not owned by root: {path}\')\n        if stat.S_ISLNK(info.st_mode) or path == root / \'dev/null\':\n            continue\n        if (root / \'wheels\') in path.parents:\n            if info.st_mode & 0o022:\n                raise RuntimeError(f\'Writable input wheel: {path.name}\')\n            continue\n        if stat.S_ISDIR(info.st_mode):\n            path.chmod(0o755)\n        elif stat.S_ISREG(info.st_mode):\n            path.chmod(0o755 if info.st_mode & 0o111 else 0o644)\n        else:\n            raise RuntimeError(f\'Unexpected runtime path type: {path}\')\n\n\ndef stage_runtime(root, wheels_dir, test_wheels, extra_packages=()):\n    root.mkdir()\n    commands = (\n        \'bash\', \'git\', \'tar\', \'gzip\', \'patch\', \'rm\', \'mkdir\', \'sed\', \'cat\', \'sleep\',\n        \'ls\', \'wc\', \'head\', \'tail\', \'find\', \'sort\', \'cut\', \'tr\', \'awk\', \'xargs\',\n        \'grep\', \'cp\', \'mv\', \'ln\', \'touch\', \'diff\', \'du\', \'env\', \'id\', \'readlink\', \'which\',\n    )\n    for name in commands:\n        binary = shutil.which(name)\n        if not binary:\n            raise RuntimeError(f\'Missing staged command {name}\')\n        stage_binary(root, binary)\n    if not (root / \'bin/bash\').is_file():\n        (root / \'bin\').mkdir(exist_ok=True)\n        (root / \'bin/bash\').symlink_to(shutil.which(\'bash\'))\n    if not (root / \'bin/sh\').is_file():\n        (root / \'bin/sh\').symlink_to(\'/bin/bash\')\n    stage_binary(root, sys.executable)\n    standard = Path(sysconfig.get_path(\'stdlib\'))\n    shutil.copytree(\n        standard, root / standard.relative_to(\'/\'),\n        ignore=shutil.ignore_patterns(\'site-packages\', \'dist-packages\', \'__pycache__\', \'sitecustomize.py\'),\n        dirs_exist_ok=True,\n    )\n    for extension in standard.glob(\'lib-dynload/*.so\'):\n        stage_binary(root, str(extension))\n    python3 = root / \'usr/local/bin/python3\'\n    if not python3.is_file():\n        python3.parent.mkdir(parents=True, exist_ok=True)\n        python3.symlink_to(sys.executable)\n    python = python3.with_name(\'python\')\n    if not python.is_file():\n        python.symlink_to(\'python3\')\n    pytest = python3.with_name(\'pytest\')\n    pytest.write_text(\'#!/usr/local/bin/python3\\nfrom pytest import console_main\\nraise SystemExit(console_main())\\n\')\n    pytest.chmod(0o755)\n    staged = stage_packages(root, (\'pytest\', \'rich\', \'fastapi\', \'httpx\', \'requests\', *extra_packages))\n    py = find_spec(\'py\')\n    if py is not None:\n        source = Path(py.origin)\n        destination = root / source.relative_to(\'/\')\n        if not destination.exists():\n            destination.parent.mkdir(parents=True, exist_ok=True)\n            shutil.copyfile(source, destination)\n    if wheels_dir is not None:\n        wheel_target = root / \'wheels\'\n        wheel_target.mkdir()\n        for source in sorted(Path(wheels_dir).glob(\'*.whl\')):\n            if source.is_symlink() or source.stat().st_uid != 0 or source.stat().st_mode & 0o022:\n                raise RuntimeError(f\'Untrusted runtime wheel {source.name}\')\n            destination = wheel_target / source.name\n            os.link(source, destination)\n    stage_test_wheels(root, test_wheels)\n    dev = root / \'dev\'\n    dev.mkdir()\n    os.mknod(dev / \'null\', stat.S_IFCHR | 0o666, os.makedev(1, 3))\n    (dev / \'null\').chmod(0o666)\n    seal_runtime(root)\n    return staged\n'}.items():
    (jail_modules / filename).write_text(module)
sys.path.insert(0, str(jail_modules))
from jail_runtime import extract_inputs, stage_runtime
from jail_manager import SubprocessManager as JailedSubprocessManager
PUBLIC_TEST_WHEELS = {'asttokens-3.0.2-py3-none-any.whl': '9da13157f5b28becde0bd374fc677dcd3c290614264eff096f167c469cd9f933', 'dirty_equals-0.11-py3-none-any.whl': 'b1d7093273fc2f9be12f443a8ead954ef6daaf6746fd42ef3a5616433ee85286', 'executing-2.3.0-py3-none-any.whl': '736e859c9f8701f11fcf516856f26f562e04776387824b43a35a1dfe21c84122', 'inline_snapshot-0.37.0-py3-none-any.whl': 'c2c7c48d102abb1cd3465469cddcb5e167b0ea89e17ad47ea545d003c3c30eb1'}

for filename, module in {'grpo_pilot.py': '"""Run a bounded, one-pass 31B GRPO pilot on admitted training prompts."""\n\nimport gc\nfrom hashlib import file_digest, sha256\nimport json\nfrom pathlib import Path\nimport re\nimport time\n\nMODEL_ID = \'google/gemma-4-31B-it-qat-q4_0-unquantized\'\nSEED = 20261125\nMIN_MIXED_ISSUES = 1\nMAX_PROMPT_TOKENS = 4096\nMAX_COMPLETION_TOKENS = 768\nLEARNING_RATE = 1e-5\nGIB = 1024**3\nSINGLE_GPU_MIN_FREE_GIB = 28\nMULTI_GPU_MIN_FREE_GIB = 14\n\nSOURCE_CONTEXT = {\n    \'fastapi_14371\': (\n        (\'fastapi/dependencies/utils.py\', (\'def analyze_param\', \'def _get_multidict_value\', \'validation_alias\')),\n        (\'fastapi/_compat/v2.py\', (\'class ModelField\', \'validation_alias\')),\n        (\'fastapi/_compat/shared.py\', (\'def get_field_info\', \'def create_model_field\')),\n    ),\n    \'rich_3535\': ((\'rich/cells.py\', (\'re.compile\', \'SINGLE_CELL\', \'def cell_len\')), ),\n    \'rich_3470\': ((\'rich/console.py\', (\'def begin_capture\', \'def end_capture\', \'def _write_buffer\')), ),\n    \'rich_4079\': ((\'rich/markdown.py\', (\'class TableDataElement\', \'def on_text\', \'highlight\')), ),\n    \'requests_7328\': ((\'src/requests/sessions.py\', (\'def resolve_redirects\', \'resp.history =\', \'def send\')), ),\n}\nISSUE_CONTEXT = {\n    \'rich_3470\': \'Several prints within a capture cause already processed output to be recorded repeatedly.\',\n    \'rich_4079\': \'Inline code syntax highlighting disappears inside Markdown table cells.\',\n}\n# Public source line spans (1-based inclusive) vetted under MAX_PROMPT_TOKENS=4096 in grpo-pilot-runs.json.\nEXTRA_LINE_RANGES = {\n    \'fastapi_14371\': ((\'fastapi/dependencies/utils.py\', 511, 550),),\n    \'rich_3535\': ((\'rich/cells.py\', 57, 167),),\n    \'rich_4079\': ((\'rich/markdown.py\', 321, 336),),\n}\n\n\ndef source_prompt(issue, statement, read_source):\n    """Provide only the public issue and excerpts from source files named before training."""\n    excerpts = []\n    remaining = 14500\n    extra_ranges = {}\n    for filename, start_line, end_line in EXTRA_LINE_RANGES.get(issue, ()):\n        extra_ranges.setdefault(filename, []).append((start_line, end_line))\n    for filename, anchors in SOURCE_CONTEXT[issue]:\n        source = read_source(filename)\n        if not source or remaining <= 0:\n            continue\n        lines = source.splitlines()\n        matches = [i for i, line in enumerate(lines) if any(anchor in line for anchor in anchors)]\n        nearby_set = {i for match in matches[:10]\n                      for i in range(max(0, match - 15), min(len(lines), match + 26))}\n        for start_line, end_line in extra_ranges.get(filename, ()):\n            lo = max(0, start_line - 1)\n            hi = min(len(lines), end_line)\n            nearby_set.update(range(lo, hi))\n        nearby = sorted(nearby_set)\n        rendered = \'\\n\'.join(f\'{i + 1:04}: {lines[i]}\' for i in nearby)\n        limit = min(8500, remaining)\n        excerpt = rendered if len(rendered) <= limit else rendered[:limit].rsplit(\'\\n\', 1)[0]\n        if excerpt:\n            excerpts.append(f\'{filename}\\n{excerpt}\')\n            remaining -= len(excerpt)\n    if not excerpts:\n        raise ValueError(f\'{issue}: no pinned source context found\')\n    issue_text = statement.strip() + \'\\n\' + ISSUE_CONTEXT.get(issue, \'\')\n    return (\'Fix the issue in the supplied checkout. Return only one valid unified diff for \'\n            \'source files. Use the excerpts to preserve indentation and surrounding context.\\n\\n\'\n            f\'{issue_text}\\n\\n\' + \'\\n\\n\'.join(excerpts))\n\n\ndef preflight_model(checkpoint, prompts, device_map=None, *, min_mixed_issues=MIN_MIXED_ISSUES):\n    """Validate architecture, language LoRA targets and token budgets without model weights."""\n    import torch\n    from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration\n\n    checkpoint = Path(checkpoint).resolve(strict=True)\n    if len(prompts) < min_mixed_issues:\n        raise ValueError(f\'The pilot requires at least {min_mixed_issues} distinct admitted training issue(s)\')\n    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)\n    text = config.text_config\n    if text.num_hidden_layers != 60 or text.hidden_size != 5376 or text.attention_dropout != 0:\n        raise ValueError(\'The loaded checkpoint did not match the Gemma 4 31B policy\')\n    targets = [\n        f\'model.language_model.layers.{layer}.self_attn.{projection}\'\n        for layer in range(text.num_hidden_layers) for projection in (\'q_proj\', \'o_proj\')\n    ]\n    with torch.device(\'meta\'):\n        model = Gemma4ForConditionalGeneration(config)\n    names = {name for name, _ in model.named_modules()}\n    if not set(targets) <= names:\n        raise ValueError(\'The checkpoint configuration did not expose the expected language LoRA targets\')\n    if device_map is not None:\n        from accelerate.utils import check_device_map\n\n        check_device_map(model, device_map)\n        if set(device_map) != {\'\'} and not set(device_map) <= names:\n            raise ValueError(\'The device map contains modules outside the pinned model\')\n    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)\n    encoded = {}\n    for issue, prompt in prompts.items():\n        if not re.fullmatch(r\'[a-z0-9_]+\', issue):\n            raise ValueError(f\'Invalid training issue ID {issue}\')\n        ids = tokenizer.apply_chat_template(\n            [{\'role\': \'user\', \'content\': prompt}], tokenize=True, return_dict=True,\n            return_tensors=\'pt\', add_generation_prompt=True, enable_thinking=False,\n        )[\'input_ids\']\n        if ids.shape[-1] > MAX_PROMPT_TOKENS:\n            raise ValueError(f\'{issue}: training prompt exceeds the frozen token budget\')\n        encoded[issue] = ids\n    return tokenizer, encoded, targets\n\n\ndef training_device_map(devices):\n    """Use one large card or place whole decoder layers across eligible CUDA cards."""\n    eligible_bf16 = sorted(\n        (row for row in devices if row[\'bf16\'] and row[\'free_bytes\'] >= MULTI_GPU_MIN_FREE_GIB * GIB),\n        key=lambda row: (-row[\'free_bytes\'], row[\'index\']),\n    )\n    eligible = eligible_bf16 or sorted(\n        (row for row in devices if row[\'free_bytes\'] >= MULTI_GPU_MIN_FREE_GIB * GIB),\n        key=lambda row: (-row[\'free_bytes\'], row[\'index\']),\n    )\n    if eligible and eligible[0][\'free_bytes\'] >= SINGLE_GPU_MIN_FREE_GIB * GIB:\n        return {\'\': eligible[0][\'index\']}\n    if len(eligible) < 2:\n        raise RuntimeError(\n            f\'The pilot requires one GPU with {SINGLE_GPU_MIN_FREE_GIB} GiB free \'\n            f\'or two with {MULTI_GPU_MIN_FREE_GIB} GiB free each\'\n        )\n    placement = [row[\'index\'] for row in eligible[:4]]\n    first, last = placement[0], placement[-1]\n    # The checkpoint ties the input embeddings to the language head on the first GPU.\n    sharded = {\n        \'model.language_model.embed_tokens\': first, \'lm_head\': first,\n        \'model.language_model.rotary_emb\': first, \'model.language_model.norm\': last,\n        \'model.vision_tower\': last, \'model.embed_vision\': last,\n    }\n    sharded.update({f\'model.language_model.layers.{layer}\': placement[layer * len(placement) // 60]\n                    for layer in range(60)})\n    return sharded\n\n\ndef atomic_write_json(path, payload):\n    """Write JSON atomically via a same-directory temp file and rename."""\n    path = Path(path)\n    tmp = path.with_name(f\'.{path.name}.tmp\')\n    tmp.write_text(json.dumps(payload, indent=2) + \'\\n\', encoding=\'utf-8\')\n    tmp.replace(path)\n\n\nasync def run_pilot(\n    checkpoint,\n    model_reference,\n    prompts,\n    score,\n    output,\n    *,\n    resume=False,\n    group_kwargs=None,\n    max_consecutive_group_errors=2,\n    min_mixed_issues=MIN_MIXED_ISSUES,\n):\n    """Train on source-only prompts and export an adapter after enough verified mixed groups."""\n    import torch\n    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n    from transformers import BitsAndBytesConfig, Gemma4ForConditionalGeneration\n\n    from grpo_group import train_group\n\n    if (isinstance(max_consecutive_group_errors, bool)\n            or not isinstance(max_consecutive_group_errors, int)\n            or max_consecutive_group_errors < 1):\n        raise ValueError(\'max_consecutive_group_errors must be an integer >= 1\')\n\n    output = Path(output)\n    output.mkdir(parents=True, exist_ok=resume)\n    devices = []\n    for index in range(torch.cuda.device_count()):\n        free_bytes, total_bytes = torch.cuda.mem_get_info(index)\n        devices.append(dict(index=index, name=torch.cuda.get_device_name(index), free_bytes=free_bytes,\n                            total_bytes=total_bytes, bf16=torch.cuda.get_device_capability(index)[0] >= 8))\n    hardware_path = output / \'grpo-hardware.json\'\n    atomic_write_json(hardware_path, {\'devices\': devices})\n    print(json.dumps({\'grpo_devices\': devices}), flush=True)\n    device_map = training_device_map(devices)\n    atomic_write_json(hardware_path, {\'devices\': devices, \'device_map\': device_map})\n    tokenizer, encoded, targets = preflight_model(\n        checkpoint, prompts, device_map, min_mixed_issues=min_mixed_issues,\n    )\n    torch.manual_seed(SEED)\n    started = time.monotonic()\n    used_indices = set(device_map.values())\n    use_bf16 = all(row[\'bf16\'] for row in devices if row[\'index\'] in used_indices)\n    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16\n    quantization = BitsAndBytesConfig(\n        load_in_4bit=True, bnb_4bit_quant_type=\'nf4\', bnb_4bit_use_double_quant=True,\n        bnb_4bit_compute_dtype=compute_dtype,\n    )\n    model = Gemma4ForConditionalGeneration.from_pretrained(\n        checkpoint, dtype=compute_dtype, device_map=device_map,\n        quantization_config=quantization, local_files_only=True,\n    )\n    text = model.config.text_config\n    if text.num_hidden_layers != 60 or text.hidden_size != 5376 or text.attention_dropout != 0:\n        raise ValueError(\'The loaded checkpoint did not match the Gemma 4 31B policy\')\n    model = prepare_model_for_kbit_training(\n        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={\'use_reentrant\': False},\n    )\n    model = get_peft_model(model, LoraConfig(\n        r=4, lora_alpha=8, lora_dropout=0, bias=\'none\', task_type=\'CAUSAL_LM\',\n        target_modules=targets,\n    ))\n    params = [(key, param) for key, param in model.named_parameters() if param.requires_grad]\n    if (len(params) != len(targets) * 2\n            or any(\'.language_model.layers.\' not in key or \'.lora_\' not in key for key, _ in params)):\n        raise ValueError(\'LoRA weights did not match the expected language attention targets\')\n    optimizer = torch.optim.AdamW((param for _, param in params), lr=LEARNING_RATE, weight_decay=0)\n    input_device = model.get_input_embeddings().weight.device\n    expected_input = device_map.get(\'model.language_model.embed_tokens\', device_map.get(\'\'))\n    if input_device.type != \'cuda\' or input_device.index != expected_input:\n        raise ValueError(\'The embedding device differs from the configured GPU\')\n\n    def weight_digest():\n        digest = sha256()\n        for key, param in params:\n            digest.update(key.encode())\n            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())\n        return digest.hexdigest()\n\n    evidence_path = output / \'grpo-training.json\'\n    checkpoint_adapter_dir = output / \'checkpoint-adapter\'\n    prior_groups = []\n    completed_issues = set()\n    initial_digest = weight_digest()\n    if resume and evidence_path.is_file():\n        prior = json.loads(evidence_path.read_text(encoding=\'utf-8\'))\n        for row in prior.get(\'groups\', []):\n            if row.get(\'status\') != \'error\' and \'instance_id\' in row:\n                prior_groups.append(row)\n                completed_issues.add(row[\'instance_id\'])\n        if \'adapter_initial_sha256\' in prior:\n            initial_digest = prior[\'adapter_initial_sha256\']\n        if any(row.get(\'optimizer_steps\') for row in prior_groups):\n            checkpoint_weights = checkpoint_adapter_dir / \'adapter_model.safetensors\'\n            if not checkpoint_weights.is_file():\n                raise ValueError(\'Cannot resume from updated GRPO groups without checkpoint-adapter weights\')\n            from peft import set_peft_model_state_dict\n            from safetensors.torch import load_file\n\n            set_peft_model_state_dict(model, load_file(str(checkpoint_weights)))\n\n    evidence = {\n        \'status\': \'running\', \'model\': MODEL_ID, \'model_reference\': model_reference, \'seed\': SEED,\n        \'hardware\': devices, \'device_map\': device_map,\n        \'input_order\': list(encoded), \'groups\': prior_groups,\n        \'adapter_initial_sha256\': initial_digest, \'max_completion_tokens\': MAX_COMPLETION_TOKENS,\n        \'lora_target_count\': len(targets),\n    }\n    if completed_issues:\n        evidence[\'resumed_completed_issues\'] = sorted(completed_issues)\n\n    extra_kwargs = dict(group_kwargs or {})\n    consecutive_errors = 0\n    for issue, ids in encoded.items():\n        if issue in completed_issues:\n            continue\n\n        async def score_issue(patch_text):\n            return await score(issue, patch_text)\n\n        try:\n            group, candidates = await train_group(\n                model, optimizer, tokenizer, ids.to(input_device), score_issue,\n                MAX_COMPLETION_TOKENS, **extra_kwargs,\n            )\n        except Exception as exc:\n            consecutive_errors += 1\n            error_entry = {\n                \'instance_id\': issue,\n                \'status\': \'error\',\n                \'error\': f\'{type(exc).__name__}: {exc}\',\n                \'optimizer_steps\': 0,\n                \'rollouts\': [],\n                \'prompt_tokens\': ids.shape[-1],\n                \'prompt_sha256\': sha256(prompts[issue].encode()).hexdigest(),\n            }\n            evidence[\'groups\'].append(error_entry)\n            print(json.dumps({\'grpo_issue\': issue, \'status\': \'error\', \'error\': error_entry[\'error\']}), flush=True)\n            if consecutive_errors >= max_consecutive_group_errors:\n                final_digest = weight_digest()\n                mixed = [row[\'instance_id\'] for row in evidence[\'groups\'] if row.get(\'optimizer_steps\')]\n                evidence.update(\n                    status=\'aborted_errors\', mixed_issues=mixed,\n                    adapter_final_sha256=final_digest, wall_seconds=time.monotonic() - started,\n                )\n                atomic_write_json(evidence_path, evidence)\n                gc.collect()\n                if torch.cuda.is_available():\n                    torch.cuda.empty_cache()\n                raise\n            atomic_write_json(evidence_path, evidence)\n        else:\n            consecutive_errors = 0\n            group.update(instance_id=issue, status=\'ok\', prompt_tokens=ids.shape[-1],\n                         prompt_sha256=sha256(prompts[issue].encode()).hexdigest())\n            evidence[\'groups\'].append(group)\n            result = output / issue\n            result.mkdir(exist_ok=resume)\n            for index, candidate in enumerate(candidates, 1):\n                (result / f\'proposal-{index}.txt\').write_text(candidate, encoding=\'utf-8\')\n            if group.get(\'optimizer_steps\'):\n                model.save_pretrained(checkpoint_adapter_dir, safe_serialization=True)\n            atomic_write_json(evidence_path, evidence)\n            print(json.dumps({\'grpo_issue\': issue, \'rewards\': [row[\'reward\'] for row in group[\'rollouts\']],\n                              \'optimizer_steps\': group[\'optimizer_steps\']}), flush=True)\n        finally:\n            gc.collect()\n            if torch.cuda.is_available():\n                torch.cuda.empty_cache()\n\n    final_digest = weight_digest()\n    mixed = [row[\'instance_id\'] for row in evidence[\'groups\'] if row[\'optimizer_steps\']]\n    evidence.update(\n        status=\'insufficient_verified_signal\', mixed_issues=mixed,\n        adapter_final_sha256=final_digest, wall_seconds=time.monotonic() - started,\n    )\n    if len(mixed) >= min_mixed_issues and final_digest != evidence[\'adapter_initial_sha256\']:\n        destination = output / \'adapter\'\n        model.save_pretrained(destination, safe_serialization=True)\n        with (destination / \'adapter_model.safetensors\').open(\'rb\') as weights:\n            evidence[\'exported_adapter_sha256\'] = file_digest(weights, \'sha256\').hexdigest()\n        evidence[\'status\'] = \'trained\'\n    atomic_write_json(evidence_path, evidence)\n    return evidence\n', 'grpo_group.py': '"""One on-policy GRPO group with verifier rewards, numerical safeguards, and optional KL/Dr. GRPO."""\n\nimport asyncio\nimport copy\nfrom hashlib import sha256\nimport inspect\nimport math\n\nimport torch\nfrom torch.nn import functional\nfrom transformers import GenerationConfig\n\nGROUP_SIZE = 4\nCLIP_RANGE = 0.2\nCLIP_HIGH = 0.28\nOPTIMIZER_STEPS = 2\nMAX_LOG_RATIO = 20.0\nMAX_GRAD_NORM = 0.5\n\n\nclass GRPOError(RuntimeError):\n    """Base error raised for unrecoverable GRPO rollout or optimization failures."""\n\n\nclass GRPONumericalError(GRPOError):\n    """Raised when log-probabilities, losses, or gradients become non-finite."""\n\n\ndef validate_verdict(verdict, *, allow_continuous=False):\n    """Validate a verifier verdict dict and return its checked scalar reward or None."""\n    binary_msg = \'Expected binary rewards or an invalid-verification result\'\n    continuous_msg = \'Expected continuous reward in [0.0, 1.0] or an invalid-verification result\'\n    if not isinstance(verdict, dict) or \'reward\' not in verdict:\n        raise ValueError(continuous_msg if allow_continuous else binary_msg)\n    value = verdict[\'reward\']\n    if value is None:\n        return None\n    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):\n        raise ValueError(continuous_msg if allow_continuous else binary_msg)\n    if allow_continuous:\n        numeric = float(value)\n        if not (0.0 <= numeric <= 1.0):\n            raise ValueError(continuous_msg)\n        return numeric\n    if value not in (0, 1):\n        raise ValueError(binary_msg)\n    return value\n\n\ndef compute_advantages(rewards, *, mode=\'grpo\', eps=1e-4):\n    """Compute per-rollout advantages using standard GRPO or Dr. GRPO (no std scaling)."""\n    if not isinstance(rewards, torch.Tensor) or rewards.ndim != 1 or rewards.numel() == 0:\n        raise ValueError(\'rewards must be a non-empty 1D torch.Tensor\')\n    if not torch.isfinite(rewards).all():\n        raise ValueError(\'rewards must contain only finite values\')\n    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:\n        raise ValueError(\'eps must be a finite non-negative number\')\n    values = rewards.to(dtype=torch.float32)\n    centered = values - values.mean()\n    if mode == \'grpo\':\n        return centered / (values.std(unbiased=False) + eps)\n    if mode == \'dr_grpo\':\n        return centered\n    raise ValueError(f\'Unknown advantage mode: {mode!r}\')\n\n\ndef _accepts_mm_token_type_ids(model):\n    """Return True if model (or its unwrapped PEFT/Accelerate base) expects mm_token_type_ids."""\n    config = getattr(model, \'config\', None)\n    if getattr(config, \'model_type\', None) == \'gemma4\':\n        return True\n    candidates = [model]\n    base = getattr(model, \'base_model\', None)\n    if base is not None:\n        candidates.append(base)\n        inner = getattr(base, \'model\', None)\n        if inner is not None:\n            candidates.append(inner)\n    for target in candidates:\n        for fn in (getattr(target, \'_old_forward\', None), getattr(target, \'forward\', None)):\n            if fn is None:\n                continue\n            try:\n                if \'mm_token_type_ids\' in inspect.signature(fn).parameters:\n                    return True\n            except (TypeError, ValueError):\n                continue\n    return False\n\n\ndef completion_logps(model, sequence, completion_tokens):\n    if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int) or completion_tokens < 1:\n        raise ValueError(\'completion_tokens must be a positive integer\')\n    if not isinstance(sequence, torch.Tensor) or sequence.ndim != 2 or sequence.shape[1] <= completion_tokens:\n        raise ValueError(\'sequence must be a 2D tensor longer than completion_tokens\')\n    forward_kwargs = {\'input_ids\': sequence, \'use_cache\': False, \'logits_to_keep\': completion_tokens + 1}\n    if _accepts_mm_token_type_ids(model):\n        forward_kwargs[\'mm_token_type_ids\'] = torch.zeros_like(sequence)\n    output = model(**forward_kwargs)\n    logits = output.logits[0, :-1].float()\n    labels = sequence[0, -completion_tokens:].to(logits.device)\n    logps = -functional.cross_entropy(logits, labels, reduction=\'none\')\n    if not torch.isfinite(logps).all():\n        raise GRPONumericalError(\'Non-finite completion log-probabilities\')\n    return logps\n\n\nasync def train_group(\n    model,\n    optimizer,\n    tokenizer,\n    prompt_ids,\n    score,\n    max_completion_length,\n    *,\n    group_size=GROUP_SIZE,\n    clip_range=CLIP_RANGE,\n    clip_high=None,\n    optimizer_steps=OPTIMIZER_STEPS,\n    advantage_mode=\'grpo\',\n    kl_coef=0.0,\n    reference_logps_fn=None,\n    max_grad_norm=MAX_GRAD_NORM,\n    max_log_ratio=MAX_LOG_RATIO,\n    score_timeout_seconds=None,\n    deduplicate_scores=True,\n    allow_continuous_rewards=False,\n    min_group_max_reward=None,\n    rollback_on_error=True,\n    temperature=1.0,\n    top_p=1.0,\n    token_length_norm=\'mean\',\n):\n    """Sample fresh diffs, verify each, and update only from a valid non-constant group."""\n    params = [param for param in model.parameters() if param.requires_grad]\n    if not params:\n        raise ValueError(\'GRPO requires trainable parameters\')\n    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:\n        raise ValueError(\'group_size must be an integer >= 2\')\n    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int) or max_completion_length < 1:\n        raise ValueError(\'max_completion_length must be an integer >= 1\')\n    if isinstance(clip_range, bool) or not isinstance(clip_range, (int, float)) or not math.isfinite(clip_range) or clip_range <= 0:\n        raise ValueError(\'clip_range must be a finite positive number\')\n    if clip_high is not None and (\n        isinstance(clip_high, bool) or not isinstance(clip_high, (int, float))\n        or not math.isfinite(clip_high) or clip_high <= 0\n    ):\n        raise ValueError(\'clip_high must be None or a finite positive number\')\n    if isinstance(optimizer_steps, bool) or not isinstance(optimizer_steps, int) or optimizer_steps < 1:\n        raise ValueError(\'optimizer_steps must be an integer >= 1\')\n    if isinstance(kl_coef, bool) or not isinstance(kl_coef, (int, float)) or not math.isfinite(kl_coef) or kl_coef < 0:\n        raise ValueError(\'kl_coef must be a finite non-negative number\')\n    if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:\n        raise ValueError(\'max_grad_norm must be a finite positive number\')\n    if isinstance(max_log_ratio, bool) or not isinstance(max_log_ratio, (int, float)) or not math.isfinite(max_log_ratio) or max_log_ratio <= 0:\n        raise ValueError(\'max_log_ratio must be a finite positive number\')\n    if token_length_norm not in {\'mean\', \'dr_grpo\'}:\n        raise ValueError(f\'Unknown token_length_norm: {token_length_norm!r}\')\n    if advantage_mode not in {\'grpo\', \'dr_grpo\'}:\n        raise ValueError(f\'Unknown advantage_mode: {advantage_mode!r}\')\n    if score_timeout_seconds is not None and (\n        isinstance(score_timeout_seconds, bool) or not isinstance(score_timeout_seconds, (int, float))\n        or not math.isfinite(score_timeout_seconds) or score_timeout_seconds <= 0\n    ):\n        raise ValueError(\'score_timeout_seconds must be None or a finite positive number\')\n    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:\n        raise ValueError(\'temperature must be a finite positive number\')\n    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):\n        raise ValueError(\'top_p must be a finite number in (0, 1]\')\n    if min_group_max_reward is not None and (\n        isinstance(min_group_max_reward, bool) or not isinstance(min_group_max_reward, (int, float))\n        or not math.isfinite(min_group_max_reward) or not (0.0 <= float(min_group_max_reward) <= 1.0)\n    ):\n        raise ValueError(\'min_group_max_reward must be None or a finite number in [0.0, 1.0]\')\n\n    generation = GenerationConfig(\n        do_sample=True, temperature=temperature, top_p=top_p, top_k=0, use_cache=True,\n        max_new_tokens=max_completion_length,\n        eos_token_id=model.generation_config.eos_token_id,\n        pad_token_id=tokenizer.pad_token_id,\n    )\n    model.eval()\n    sequences, candidates, verdicts = [], [], []\n    verdict_cache = {}\n    cache_hits = 0\n    for _ in range(group_size):\n        with torch.no_grad():\n            sequence = model.generate(\n                input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),\n                generation_config=generation,\n            )\n        completion = sequence[0, prompt_ids.shape[-1]:]\n        if not completion.numel():\n            raise GRPOError(\'The model generated no completion tokens\')\n        token_count = int(completion.numel())\n        sequences.append((sequence, token_count))\n        candidate = tokenizer.decode(completion, skip_special_tokens=True)\n        candidates.append(candidate)\n        digest = sha256(candidate.encode()).hexdigest()\n        if deduplicate_scores and digest in verdict_cache:\n            verdict = dict(verdict_cache[digest])\n            verdict[\'cached_verdict\'] = True\n            cache_hits += 1\n        else:\n            try:\n                coro = score(candidate)\n                if score_timeout_seconds is not None:\n                    verdict = await asyncio.wait_for(coro, timeout=score_timeout_seconds)\n                else:\n                    verdict = await coro\n            except ValueError:\n                raise\n            except asyncio.TimeoutError as exc:\n                verdict = {\n                    \'label\': \'runner_error\',\n                    \'reward\': None,\n                    \'scorer_error\': f\'{type(exc).__name__}: {exc}\',\n                    \'timed_out\': True,\n                }\n            except Exception as exc:\n                verdict = {\n                    \'label\': \'runner_error\',\n                    \'reward\': None,\n                    \'scorer_error\': f\'{type(exc).__name__}: {exc}\',\n                    \'timed_out\': False,\n                }\n            validate_verdict(verdict, allow_continuous=allow_continuous_rewards)\n            if deduplicate_scores:\n                verdict_cache[digest] = dict(verdict)\n        verdicts.append({\n            **verdict,\n            \'completion_tokens\': token_count,\n            \'completion_sha256\': digest,\n        })\n\n    values = [validate_verdict(verdict, allow_continuous=allow_continuous_rewards) for verdict in verdicts]\n    unique_completions = len({verdict[\'completion_sha256\'] for verdict in verdicts})\n    summary = {\n        \'rollouts\': verdicts,\n        \'optimizer_steps\': 0,\n        \'unique_completions\': unique_completions,\n        \'cache_hits\': cache_hits,\n        \'advantage_mode\': advantage_mode,\n        \'skip_reason\': None,\n    }\n    if None in values:\n        summary[\'skip_reason\'] = \'invalid_reward\'\n        return summary, candidates\n    if max(values) - min(values) <= 1e-8:\n        summary[\'skip_reason\'] = \'zero_variance\'\n        return summary, candidates\n    if min_group_max_reward is not None and max(values) + 1e-8 < float(min_group_max_reward):\n        summary[\'skip_reason\'] = \'below_min_reward\'\n        return summary, candidates\n\n    rewards = torch.tensor(values, device=prompt_ids.device, dtype=torch.float32)\n    advantages = compute_advantages(rewards, mode=advantage_mode)\n    with torch.no_grad():\n        previous = [completion_logps(model, sequence, count).detach() for sequence, count in sequences]\n        if kl_coef > 0.0:\n            if reference_logps_fn is not None:\n                references = []\n                for sequence, count in sequences:\n                    ref_lp = reference_logps_fn(sequence, count).detach()\n                    if not torch.isfinite(ref_lp).all():\n                        raise GRPONumericalError(\'Non-finite reference log-probabilities\')\n                    references.append(ref_lp)\n            else:\n                references = previous\n        else:\n            references = [None] * group_size\n\n    param_snapshot = [param.detach().clone() for param in params] if rollback_on_error else None\n    optim_snapshot = copy.deepcopy(optimizer.state_dict()) if rollback_on_error else None\n\n    # Gemma has no nonzero model dropout in this pilot. Train mode enables its checkpointing.\n    model.train()\n    low = 1.0 - clip_range\n    high = 1.0 + (clip_range if clip_high is None else clip_high)\n    losses = []\n    try:\n        for _ in range(optimizer_steps):\n            optimizer.zero_grad(set_to_none=True)\n            total_loss = 0.0\n            total_kl_penalty = 0.0\n            total_approx_kl = 0.0\n            total_clipped_tokens = 0\n            total_tokens = 0\n            max_abs_log_ratio = 0.0\n            for (sequence, count), old_logps, ref_logps, advantage in zip(\n                sequences, previous, references, advantages, strict=True,\n            ):\n                current_logps = completion_logps(model, sequence, count)\n                raw_log_ratio = current_logps - old_logps.to(current_logps.device)\n                step_max_lr = float(raw_log_ratio.detach().abs().max().item())\n                if not math.isfinite(step_max_lr):\n                    raise GRPONumericalError(\'Non-finite log-ratio\')\n                if step_max_lr > max_abs_log_ratio:\n                    max_abs_log_ratio = step_max_lr\n                log_ratio = raw_log_ratio.clamp(-max_log_ratio, max_log_ratio)\n                ratio = log_ratio.exp()\n                clipped = ratio.clamp(low, high)\n                adv = advantage.to(ratio.device)\n                surrogate = -torch.minimum(ratio * adv, clipped * adv)\n                if token_length_norm == \'mean\':\n                    policy_loss = surrogate.mean() / group_size\n                else:\n                    policy_loss = surrogate.sum() / (max_completion_length * group_size)\n\n                with torch.no_grad():\n                    is_clipped = ((adv > 0) & (ratio > high)) | ((adv < 0) & (ratio < low))\n                    total_clipped_tokens += int(is_clipped.sum().item())\n                    total_tokens += int(ratio.numel())\n                    total_approx_kl += float(((ratio - 1.0) - log_ratio).mean().item()) / group_size\n\n                if kl_coef > 0.0:\n                    log_r = (ref_logps.to(current_logps.device) - current_logps).clamp(-max_log_ratio, max_log_ratio)\n                    kl = (log_r.exp() - log_r - 1.0).mean()\n                    kl_term = kl_coef * kl / group_size\n                    loss = policy_loss + kl_term\n                    total_kl_penalty += float(kl_term.detach().item())\n                else:\n                    loss = policy_loss\n\n                if not torch.isfinite(loss):\n                    raise GRPONumericalError(\'Non-finite GRPO loss\')\n                loss.backward()\n                total_loss += float(loss.item())\n\n            try:\n                grad_norm = torch.nn.utils.clip_grad_norm_(\n                    params, max_norm=max_grad_norm, error_if_nonfinite=True,\n                )\n            except RuntimeError as exc:\n                raise GRPONumericalError(f\'Non-finite gradient norm: {exc}\') from exc\n            grad_norm_val = float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)\n            if not math.isfinite(total_loss) or not math.isfinite(grad_norm_val):\n                raise GRPONumericalError(\'Non-finite GRPO group loss\')\n            optimizer.step()\n            losses.append({\n                \'loss\': total_loss,\n                \'gradient_norm\': grad_norm_val,\n                \'clip_fraction\': total_clipped_tokens / max(1, total_tokens),\n                \'approx_kl\': total_approx_kl,\n                \'kl_penalty\': total_kl_penalty,\n                \'max_abs_log_ratio\': max_abs_log_ratio,\n            })\n    except Exception:\n        if rollback_on_error:\n            optimizer.zero_grad(set_to_none=True)\n            with torch.no_grad():\n                for param, saved in zip(params, param_snapshot, strict=True):\n                    param.copy_(saved)\n            optimizer.load_state_dict(optim_snapshot)\n        raise\n\n    summary.update(optimizer_steps=len(losses), optimization=losses)\n    return summary, candidates\n'}.items():
    (jail_modules / filename).write_text(module)
OUTPUT.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix='grpo-reward-inputs-') as directory:
    work = Path(directory)
    (work / 'tasks.jsonl').symlink_to(DATA / 'tasks.jsonl')
    (work / 'sample_submission').symlink_to(DATA / 'sample_submission', target_is_directory=True)
    for record in ADMITTED:
        for entry in record['snapshot_inputs'].values():
            relative = Path(entry['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid staged snapshot path')
            target = work / 'snapshots' / relative
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DATA / 'snapshots' / relative, target)
    (OUTPUT / 'grpo-pilot-provenance.json').write_text(json.dumps({'run': {'notebook_id': 147668585, 'version': 6, 'gpu_hours': 0, 'output_id': 374526080, 'status': 'COMPLETE'}, 'results_sha256': '2e3911389eb46139dfc63fabb49fea50da31b1ccf14be325290a0eed9e75626d', 'model_mount_run': {'notebook_id': 147672970, 'version': 2, 'gpu_hours': 0, 'output_id': 374527992, 'status': 'COMPLETE'}, 'model_mount': {'run': {'notebook_id': 147672970, 'version': 2, 'gpu_hours': 0, 'output_id': 374527992, 'status': 'COMPLETE'}, 'reference': 'google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2', 'mount': '/kaggle/input/models/google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2', 'files': {'config.json': {'sha256': '95b105ad23b315067985415e721ab9c19cfcf90918b34ea0fa479a08489d86b7', 'matches_hf_revision': True}, 'tokenizer.json': {'sha256': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f', 'matches_hf_revision': True}, 'tokenizer_config.json': {'sha256': 'a1bab8c81ed15fa6ce912ec993c66cb49392e0487fb1ea5f5f11ea3618683627', 'matches_hf_revision': False}, 'chat_template.jinja': {'sha256': '94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413', 'matches_hf_revision': False}, 'generation_config.json': {'sha256': 'b69207f9be617e982d13cc273cce6fd88c98dda99a4bdc5e2d52ffe0a0d9f0a9', 'matches_hf_revision': True}}, 'weight_shards': {'model-00001-of-00002.safetensors': 49784788364, 'model-00002-of-00002.safetensors': 12761549884}}, 'shaped_grpo': True, 'grpo_group_kwargs': {'advantage_mode': 'dr_grpo', 'token_length_norm': 'mean', 'clip_high': 0.28, 'allow_continuous_rewards': True, 'min_group_max_reward': 0.150001, 'deduplicate_scores': True, 'score_timeout_seconds': 360, 'rollback_on_error': True}, 'module_sha256': {'grpo_pilot.py': 'd48513a180238cea8e0aa0b4a22b73ecb271cb2fe42cefd19ec5fda33d8fc1bf', 'grpo_group.py': '88c6f142294691f5adb00e1ab7c0c5a55a65cf95eb64b4fa6f1dddc37677ab27'}, 'training_wheels': {'dataset': 'aakashv100/gemma-verifier-grpo-wheels/1', 'hashes': {'transformers-5.5.4-py3-none-any.whl': '0bd6281b82966fe5a7a16f553ea517a9db1dee6284d7cb224dfd88fc0dd1c167', 'bitsandbytes-0.49.2-py3-none-manylinux_2_24_x86_64.whl': '54b771f06e1a3c73af5c7f16ccf0fc23a846052813d4b008d10cb6e017dd1c8c'}}}, indent=2) + '\n')
    asyncio.run(train_verified(work, OUTPUT, ADMITTED, {'run': {'notebook_id': 147672970, 'version': 2, 'gpu_hours': 0, 'output_id': 374527992, 'status': 'COMPLETE'}, 'reference': 'google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2', 'mount': '/kaggle/input/models/google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2', 'files': {'config.json': {'sha256': '95b105ad23b315067985415e721ab9c19cfcf90918b34ea0fa479a08489d86b7', 'matches_hf_revision': True}, 'tokenizer.json': {'sha256': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f', 'matches_hf_revision': True}, 'tokenizer_config.json': {'sha256': 'a1bab8c81ed15fa6ce912ec993c66cb49392e0487fb1ea5f5f11ea3618683627', 'matches_hf_revision': False}, 'chat_template.jinja': {'sha256': '94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413', 'matches_hf_revision': False}, 'generation_config.json': {'sha256': 'b69207f9be617e982d13cc273cce6fd88c98dda99a4bdc5e2d52ffe0a0d9f0a9', 'matches_hf_revision': True}}, 'weight_shards': {'model-00001-of-00002.safetensors': 49784788364, 'model-00002-of-00002.safetensors': 12761549884}}))
