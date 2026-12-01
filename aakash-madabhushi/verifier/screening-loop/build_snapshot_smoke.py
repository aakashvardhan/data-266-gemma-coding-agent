"""Build the private competition-attached CPU smoke for two frozen checkouts."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from build_control import BENCHMARK, PUBLIC_TEST_WHEEL_INPUT, embedded_jail
from build_score import FILES


def build(destination, inputs_ref, inputs_sha):
    ids = ('fastapi_15745', 'fastapi_14266')
    manifest = json.loads((BENCHMARK / 'task-manifest.json').read_text())
    by_id = {row['instance_id']: row for row in manifest['ordered_tasks']}
    frozen = [by_id[issue] for issue in ids]
    inherited = (FILES / 'replay.py').read_text()
    preamble = inherited.split('def unpack_inputs(', 1)[0]
    install = inherited[inherited.index('def install_harness('):inherited.index('def junit_totals(')]
    smoke = Path(__file__).with_name('jail_snapshot_smoke.py').read_text()
    program = preamble + install + """
from tempfile import mkdtemp
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
install_harness()
""" + embedded_jail() + smoke + f"""
with TemporaryDirectory(prefix='snapshot-smoke-inputs-') as directory:
    exported = Path(directory)
    extract_inputs({inputs_ref!r}, {inputs_sha!r}, exported)
    runtime = exported / 'jail-runtime'
    package_versions = stage_runtime(runtime, exported / 'wheels', PUBLIC_TEST_WHEELS)
    manager = JailedSubprocessManager(runtime)
    print(json.dumps({{'read_only_runtime': package_versions}}), flush=True)
    smoke(exported, manager, OUTPUT, {frozen!r})
"""
    ast.parse(program)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'smoke.py').write_text(program)
    metadata = json.loads((FILES / 'kernel-metadata.json').read_text())
    metadata.update(id='aakashv100/gemma-verifier-jail-snapshot-smoke',
                    title='Gemma Verifier Jail Snapshot Smoke', code_file='smoke.py',
                    dataset_sources=['metric/gemma-4-developer-agent-wheelhouse', PUBLIC_TEST_WHEEL_INPUT],
                    kernel_sources=[inputs_ref])
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(program.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('inputs_ref')
    parser.add_argument('inputs_sha')
    args = parser.parse_args()
    print(build(args.destination, args.inputs_ref, args.inputs_sha))
