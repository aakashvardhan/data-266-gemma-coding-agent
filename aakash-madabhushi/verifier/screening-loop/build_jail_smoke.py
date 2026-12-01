"""Build the private CPU notebook that runs the jailed harness fixture."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from build_score import FILES


def build(destination):
    here = Path(__file__).resolve().parent
    modules = ('jail_exec.py', 'jail_smoke.py', 'jail_harness_smoke.py')
    sources = {name: (here / name).read_text() for name in modules}
    for source in sources.values():
        ast.parse(source)
    inherited = (FILES / 'replay.py').read_text()
    preamble = inherited.split('def unpack_inputs(', 1)[0]
    install = inherited[inherited.index('def install_harness('):inherited.index('def junit_totals(')]
    invoke = f"""
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
install_harness()
with TemporaryDirectory(prefix='jail-smoke-sources-') as directory:
    for name, content in {sources!r}.items():
        (Path(directory) / name).write_text(content)
    sys.path.insert(0, directory)
    from jail_harness_smoke import smoke_harness
    evidence = smoke_harness()
write_json(OUTPUT.parent / 'jail-harness-smoke.json', evidence)
print(json.dumps(evidence), flush=True)
"""
    program = preamble + install + invoke
    ast.parse(program)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'smoke.py').write_text(program)
    metadata = json.loads((FILES / 'kernel-metadata.json').read_text())
    metadata.update(id='aakashv100/gemma-verifier-jail-harness-smoke',
                    title='Gemma Verifier Jail Harness Smoke', code_file='smoke.py',
                    dataset_sources=['metric/gemma-4-developer-agent-wheelhouse'])
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(program.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(build(args.destination))
