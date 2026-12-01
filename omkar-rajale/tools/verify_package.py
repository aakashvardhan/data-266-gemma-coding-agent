"""Verify the packaged evidence without running notebooks or models."""
from pathlib import Path
import hashlib,json,zipfile
root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/'manifests/package_files.json').read_text(encoding='utf-8'))
for item in manifest:
    p=root/item['path']
    assert p.is_file(), f"Missing: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'], f"Changed: {p}"
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None, f"Corrupt archive: {p}"
catalog=json.loads((root/'metrics/experiment_catalog.json').read_text(encoding='utf-8'))
assert next(r for r in catalog if r['id']=='O6-prepared')['resolved'] is None
assert not list((root/'experiments/Exp8-Existing-Tests-First/results').glob('*'))
assert not list(root.rglob('*.whl'))
print(f"Verified {len(manifest)} packaged files, archive integrity and pending status. No model executed.")
