"""Unit tests for shared Kaggle submission helpers in submission_common.py."""

from __future__ import annotations

import ast
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from submission_common import (
    ADAPTER_NAME,
    SERVING_MODEL_ID,
    load_adapter_files,
    validate_archive_members,
    validate_declared_adapters,
    write_deterministic_zip,
    write_kaggle_submission_notebook,
)


def _synthetic_safetensors(num_tensors: int = 2, payload_bytes_per_tensor: int = 16) -> bytes:
    header_obj = {}
    offset = 0
    for idx in range(num_tensors):
        name = f'base_model.model.model.language_model.layers.{idx}.self_attn.q_proj.lora_A.weight'
        header_obj[name] = {
            'dtype': 'U8',
            'shape': [payload_bytes_per_tensor],
            'data_offsets': [offset, offset + payload_bytes_per_tensor],
        }
        offset += payload_bytes_per_tensor
    header = json.dumps(header_obj).encode('utf-8')
    return len(header).to_bytes(8, 'little') + header + (b'\x00' * offset)


def _make_zip_bytes(entries: list[tuple[str | ZipInfo, bytes]]) -> bytes:
    buf = io.BytesIO()
    with ZipFile(buf, 'w') as zf:
        for entry, data in entries:
            zf.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


class SubmissionCommonTest(unittest.TestCase):
    def test_write_deterministic_zip_is_order_independent_and_returns_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files_a = {
                'prompts/solver.md': b'# solver\n',
                'agent.yaml': b'agent_class: LlmAgent\n',
                'configs/sampling.yaml': b'temperature: 0.2\n',
            }
            files_b = {
                'configs/sampling.yaml': b'temperature: 0.2\n',
                'agent.yaml': b'agent_class: LlmAgent\n',
                'prompts/solver.md': b'# solver\n',
            }
            zip_a = root / 'a' / 'submission.zip'
            zip_b = root / 'b' / 'submission.zip'
            names_a, payload_a, digest_a, hashes_a = write_deterministic_zip(zip_a, files_a)
            names_b, payload_b, digest_b, hashes_b = write_deterministic_zip(zip_b, files_b)

            self.assertEqual(names_a, ['agent.yaml', 'configs/sampling.yaml', 'prompts/solver.md'])
            self.assertEqual(names_a, names_b)
            self.assertEqual(payload_a, payload_b)
            self.assertEqual(digest_a, digest_b)
            self.assertEqual(digest_a, sha256(payload_a).hexdigest())
            self.assertEqual(hashes_a, hashes_b)
            self.assertEqual(hashes_a['agent.yaml'], sha256(files_a['agent.yaml']).hexdigest())

            with ZipFile(zip_a) as zf:
                self.assertEqual(zf.namelist(), names_a)
                self.assertIsNone(zf.testzip())
                for info in zf.infolist():
                    self.assertEqual(info.create_system, 3)
                    self.assertEqual(info.external_attr, 0o100644 << 16)

    def test_load_adapter_files_normalizes_config_and_rejects_invalid_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ad = root / 'good_adapter'
            ad.mkdir()
            (ad / 'adapter_config.json').write_text(
                json.dumps({
                    'r': 8,
                    'lora_alpha': 16,
                    'lora_dropout': 0.05,
                    'bias': 'none',
                    'peft_type': 'LORA',
                    'task_type': 'CAUSAL_LM',
                    'target_modules': [
                        'model.layers.0.self_attn.q_proj',
                        'model.layers.1.self_attn.q_proj',
                        'model.layers.0.self_attn.o_proj',
                    ],
                }),
                encoding='utf-8',
            )
            wt_bytes = _synthetic_safetensors(num_tensors=3)
            (ad / 'adapter_model.safetensors').write_bytes(wt_bytes)

            loaded = load_adapter_files(ad)
            cfg_key = f'adapters/{ADAPTER_NAME}/adapter_config.json'
            wt_key = f'adapters/{ADAPTER_NAME}/adapter_model.safetensors'
            self.assertEqual(set(loaded.keys()), {cfg_key, wt_key})
            self.assertEqual(loaded[wt_key], wt_bytes)

            cfg = json.loads(loaded[cfg_key].decode('utf-8'))
            self.assertEqual(cfg['r'], 8)
            self.assertEqual(cfg['lora_alpha'], 16)
            self.assertEqual(cfg['lora_dropout'], 0.05)
            self.assertEqual(cfg['target_modules'], ['q_proj', 'o_proj'])
            self.assertIs(cfg['inference_mode'], True)
            self.assertEqual(cfg['base_model_name_or_path'], SERVING_MODEL_ID)

            # Custom adapter name works; unsafe adapter name rejected
            loaded_custom = load_adapter_files(ad, adapter_name='custom_lora')
            self.assertIn('adapters/custom_lora/adapter_config.json', loaded_custom)
            with self.assertRaises(ValueError):
                load_adapter_files(ad, adapter_name='../escape')

            # Missing weights file rejected
            missing_dir = root / 'missing_weights'
            missing_dir.mkdir()
            (missing_dir / 'adapter_config.json').write_text(json.dumps({'r': 8, 'lora_alpha': 16}))
            with self.assertRaises(ValueError):
                load_adapter_files(missing_dir)

            # Corrupt safetensors rejected
            bad_st_dir = root / 'bad_st'
            bad_st_dir.mkdir()
            (bad_st_dir / 'adapter_config.json').write_text(json.dumps({'r': 8, 'lora_alpha': 16}))
            (bad_st_dir / 'adapter_model.safetensors').write_bytes(b'not-a-safetensors-file')
            with self.assertRaises(ValueError):
                load_adapter_files(bad_st_dir)

            # Invalid rank/bool/peft_type/JSON rejected
            for bad_cfg in (
                {'r': 0, 'lora_alpha': 16, 'peft_type': 'LORA'},
                {'r': True, 'lora_alpha': 16, 'peft_type': 'LORA'},
                {'r': 8, 'lora_alpha': False, 'peft_type': 'LORA'},
                {'r': 8, 'lora_alpha': 16, 'peft_type': 'PREFIX_TUNING'},
            ):
                bad_cfg_dir = root / f'bad_cfg_{len(str(bad_cfg))}_{bad_cfg.get("r")}_{bad_cfg.get("peft_type")}'
                bad_cfg_dir.mkdir(exist_ok=True)
                (bad_cfg_dir / 'adapter_config.json').write_text(json.dumps(bad_cfg))
                (bad_cfg_dir / 'adapter_model.safetensors').write_bytes(wt_bytes)
                with self.assertRaises(ValueError):
                    load_adapter_files(bad_cfg_dir)

            corrupt_json_dir = root / 'corrupt_json'
            corrupt_json_dir.mkdir()
            (corrupt_json_dir / 'adapter_config.json').write_text('{not-json', encoding='utf-8')
            (corrupt_json_dir / 'adapter_model.safetensors').write_bytes(wt_bytes)
            with self.assertRaises(ValueError):
                load_adapter_files(corrupt_json_dir)

            str_target_dir = root / 'str_target'
            str_target_dir.mkdir()
            (str_target_dir / 'adapter_config.json').write_text(
                json.dumps({'r': 8, 'lora_alpha': 16, 'target_modules': 'model.layers.0.self_attn.v_proj'}),
                encoding='utf-8',
            )
            (str_target_dir / 'adapter_model.safetensors').write_bytes(wt_bytes)
            loaded_str_target = load_adapter_files(str_target_dir)
            cfg_str_target = json.loads(loaded_str_target[cfg_key].decode('utf-8'))
            self.assertEqual(cfg_str_target['target_modules'], ['v_proj'])

    def test_validate_archive_members_checks_security_extensions_and_size(self):
        allowed = frozenset({'.yaml', '.md', '.json'})

        # Valid archive with directory entry ignored
        good_bytes = _make_zip_bytes([
            ('prompts/', b''),
            ('agent.yaml', b'agent_class: LlmAgent\n'),
            ('prompts/solver.md', b'# hi\n'),
        ])
        with ZipFile(io.BytesIO(good_bytes)) as zf:
            names, total_size = validate_archive_members(zf, allowed_extensions=allowed)
        self.assertEqual(names, {'agent.yaml', 'prompts/solver.md'})
        self.assertEqual(total_size, len(b'agent_class: LlmAgent\n') + len(b'# hi\n'))

        # Duplicate entries rejected
        dup_bytes = _make_zip_bytes([
            ('agent.yaml', b'a: 1\n'),
            ('agent.yaml', b'a: 2\n'),
        ])
        with ZipFile(io.BytesIO(dup_bytes)) as zf:
            with self.assertRaises(ValueError):
                validate_archive_members(zf, allowed_extensions=allowed)

        # Leading slash, leading backslash, forward traversal, backslash traversal, drive letter rejected
        for unsafe_path in (
            '/etc/passwd.md',
            '\\windows\\win.md',
            'prompts/../evil.md',
            'prompts\\..\\evil.md',
            'C:\\evil.md',
        ):
            unsafe_bytes = _make_zip_bytes([(unsafe_path, b'x')])
            with ZipFile(io.BytesIO(unsafe_bytes)) as zf:
                with self.assertRaises(ValueError, msg=f'Should reject {unsafe_path!r}'):
                    validate_archive_members(zf, allowed_extensions=allowed)

        # Symlink rejected
        sym = ZipInfo('prompts/link.md')
        sym.create_system = 3
        sym.external_attr = 0o120777 << 16
        sym_bytes = _make_zip_bytes([(sym, b'/etc/passwd')])
        with ZipFile(io.BytesIO(sym_bytes)) as zf:
            with self.assertRaises(ValueError):
                validate_archive_members(zf, allowed_extensions=allowed)

        # Disallowed extension rejected; allowed when in allowed_extensions
        py_bytes = _make_zip_bytes([('skills/verify/check.py', b'print(1)\n')])
        with ZipFile(io.BytesIO(py_bytes)) as zf:
            with self.assertRaises(ValueError):
                validate_archive_members(zf, allowed_extensions=allowed)
            names_with_py, _ = validate_archive_members(zf, allowed_extensions=allowed | {'.py'})
            self.assertEqual(names_with_py, {'skills/verify/check.py'})

        # Uncompressed size limit enforced
        with ZipFile(io.BytesIO(good_bytes)) as zf:
            with self.assertRaises(ValueError):
                validate_archive_members(zf, allowed_extensions=allowed, max_bytes=10)

        # Corrupt CRC member rejected by testzip
        corrupt = bytearray(good_bytes)
        idx = corrupt.find(b'agent_class')
        self.assertGreater(idx, 0)
        # Flip a byte inside the compressed/stored payload or CRC field
        with ZipFile(io.BytesIO(good_bytes)) as zf:
            info = zf.getinfo('agent.yaml')
            # Corrupt the CRC32 in local file header (offset 14..18 from header_offset)
            crc_pos = info.header_offset + 14
            corrupt[crc_pos] ^= 0xFF
        with ZipFile(io.BytesIO(bytes(corrupt))) as zf:
            with self.assertRaises(ValueError):
                validate_archive_members(zf, allowed_extensions=allowed)

    def test_validate_declared_adapters_enforces_serving_contract_and_no_strays(self):
        good_cfg = {
            'peft_type': 'LORA',
            'inference_mode': True,
            'r': 16,
            'lora_alpha': 32,
            'target_modules': ['q_proj', 'o_proj'],
        }
        good_st = _synthetic_safetensors(num_tensors=3)

        # No adapters declared, no adapter files -> valid
        empty_zip = _make_zip_bytes([('agent.yaml', b'a: 1\n')])
        with ZipFile(io.BytesIO(empty_zip)) as zf:
            adapters, tensors = validate_declared_adapters(zf, {'agent.yaml'}, [])
        self.assertEqual(adapters, [])
        self.assertEqual(tensors, 0)

        # Valid declared adapter (deduplicated across multiple agents)
        valid_zip = _make_zip_bytes([
            ('agent.yaml', b'a: 1\n'),
            ('adapters/rest_em_lora/adapter_config.json', json.dumps(good_cfg).encode('utf-8')),
            ('adapters/rest_em_lora/adapter_model.safetensors', good_st),
        ])
        with ZipFile(io.BytesIO(valid_zip)) as zf:
            adapters, tensors = validate_declared_adapters(
                zf,
                set(zf.namelist()),
                ['rest_em_lora', 'rest_em_lora'],
            )
        self.assertEqual(adapters, ['rest_em_lora'])
        self.assertEqual(tensors, 3)

        # Undeclared adapter files rejected when no adapters declared
        with ZipFile(io.BytesIO(valid_zip)) as zf:
            with self.assertRaises(ValueError):
                validate_declared_adapters(zf, set(zf.namelist()), [])

        # Extra undeclared adapter file alongside valid adapter rejected
        extra_zip = _make_zip_bytes([
            ('adapters/rest_em_lora/adapter_config.json', json.dumps(good_cfg).encode('utf-8')),
            ('adapters/rest_em_lora/adapter_model.safetensors', good_st),
            ('adapters/stray/adapter_config.json', json.dumps(good_cfg).encode('utf-8')),
        ])
        with ZipFile(io.BytesIO(extra_zip)) as zf:
            with self.assertRaises(ValueError):
                validate_declared_adapters(zf, set(zf.namelist()), ['rest_em_lora'])

        # Missing declared adapter weights rejected
        missing_wt = _make_zip_bytes([
            ('adapters/rest_em_lora/adapter_config.json', json.dumps(good_cfg).encode('utf-8')),
        ])
        with ZipFile(io.BytesIO(missing_wt)) as zf:
            with self.assertRaises(ValueError):
                validate_declared_adapters(zf, set(zf.namelist()), ['rest_em_lora'])

        # Corrupt adapter_config.json variants rejected
        bad_configs = [
            good_cfg | {'peft_type': 'IA3'},
            good_cfg | {'inference_mode': False},
            good_cfg | {'r': 0},
            good_cfg | {'r': True},
            good_cfg | {'lora_alpha': -4},
            good_cfg | {'lora_alpha': True},
            good_cfg | {'target_modules': []},
            good_cfg | {'target_modules': ''},
        ]
        for bad_cfg in bad_configs:
            bad_zip = _make_zip_bytes([
                ('adapters/rest_em_lora/adapter_config.json', json.dumps(bad_cfg).encode('utf-8')),
                ('adapters/rest_em_lora/adapter_model.safetensors', good_st),
            ])
            with ZipFile(io.BytesIO(bad_zip)) as zf:
                with self.assertRaises(ValueError, msg=f'Should reject config {bad_cfg}'):
                    validate_declared_adapters(zf, set(zf.namelist()), ['rest_em_lora'])

        # Corrupt safetensors payload rejected
        bad_st_zip = _make_zip_bytes([
            ('adapters/rest_em_lora/adapter_config.json', json.dumps(good_cfg).encode('utf-8')),
            ('adapters/rest_em_lora/adapter_model.safetensors', b'corrupt-bytes-12345678'),
        ])
        with ZipFile(io.BytesIO(bad_st_zip)) as zf:
            with self.assertRaises(ValueError):
                validate_declared_adapters(zf, set(zf.namelist()), ['rest_em_lora'])

        # Corrupt adapter_config.json JSON rejected
        bad_json_zip = _make_zip_bytes([
            ('adapters/rest_em_lora/adapter_config.json', b'{bad-json'),
            ('adapters/rest_em_lora/adapter_model.safetensors', good_st),
        ])
        with ZipFile(io.BytesIO(bad_json_zip)) as zf:
            with self.assertRaises(ValueError):
                validate_declared_adapters(zf, set(zf.namelist()), ['rest_em_lora'])

    def test_write_kaggle_submission_notebook_inline_and_external_branches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Create a mock benchmark_dir with kernel-metadata.json including machine_shape
            bench = root / 'bench'
            bench.mkdir()
            (bench / 'kernel-metadata.json').write_text(
                json.dumps({
                    'language': 'python',
                    'kernel_type': 'notebook',
                    'enable_internet': False,
                    'machine_shape': 'NvidiaTeslaT4',
                    'competition_sources': ['gemma-4-developer-agent'],
                    'kernel_sources': [],
                }),
                encoding='utf-8',
            )

            # 1. Small payload (<= 2 MiB) -> inline base64 branch
            small_dir = root / 'small'
            small_files = {'agent.yaml': b'agent_class: LlmAgent\n', 'prompts/p.md': b'hello\n'}
            ordered, payload, digest, file_hashes = write_deterministic_zip(
                small_dir / 'submission.zip', small_files,
            )
            self.assertLessEqual(len(payload), 2 * 1024 * 1024)

            write_kaggle_submission_notebook(
                small_dir,
                slug='test-small-sub',
                title=None,
                payload=payload,
                digest=digest,
                ordered_names=ordered,
                file_hashes=file_hashes,
                cell_id='create-submission-test',
                public=True,
                dataset_source=None,
                benchmark_dir=bench,
            )

            nb_path = small_dir / 'test-small-sub.ipynb'
            self.assertTrue(nb_path.is_file())
            nb = json.loads(nb_path.read_text(encoding='utf-8'))
            self.assertEqual(nb['nbformat'], 4)
            self.assertEqual(nb['cells'][0]['id'], 'create-submission-test')
            src = ''.join(nb['cells'][0]['source'])
            ast.parse(src)
            self.assertIn('b64decode(', src)
            self.assertIn(digest, src)

            # Execute generated inline script redirected to temp output path to verify real zip fidelity
            out_check = root / 'executed_submission.zip'
            exec_src = src.replace('/kaggle/working/submission.zip', str(out_check))
            exec(compile(exec_src, '<small-nb>', 'exec'), {})
            self.assertEqual(out_check.read_bytes(), payload)

            meta = json.loads((small_dir / 'kernel-metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['id'], 'aakashv100/test-small-sub')
            self.assertEqual(meta['title'], 'Test Small Sub')
            self.assertEqual(meta['code_file'], 'test-small-sub.ipynb')
            self.assertFalse(meta['is_private'])
            self.assertFalse(meta['enable_gpu'])
            self.assertNotIn('machine_shape', meta)
            self.assertEqual(meta['competition_sources'], ['gemma-4-developer-agent'])
            self.assertEqual(meta['dataset_sources'], [])

            # 2. Large payload (> 2 MiB) -> external /kaggle/input copy branch
            big_dir = root / 'big'
            incompressible = os.urandom(2_200_000)
            big_ordered, big_payload, big_digest, big_hashes = write_deterministic_zip(
                big_dir / 'submission.zip', {'weights.safetensors': incompressible},
            )
            self.assertGreater(len(big_payload), 2 * 1024 * 1024)

            write_kaggle_submission_notebook(
                big_dir,
                slug='test-big-sub',
                title='Custom Big Title',
                payload=big_payload,
                digest=big_digest,
                ordered_names=big_ordered,
                file_hashes=big_hashes,
                cell_id='create-submission-big',
                public=False,
                dataset_source='aakashv100/big-bundle',
                benchmark_dir=None,
            )

            big_nb_path = big_dir / 'test-big-sub.ipynb'
            self.assertTrue(big_nb_path.is_file())
            self.assertLess(big_nb_path.stat().st_size, 20_000)
            big_nb = json.loads(big_nb_path.read_text(encoding='utf-8'))
            self.assertEqual(big_nb['cells'][0]['id'], 'create-submission-big')
            big_src = ''.join(big_nb['cells'][0]['source'])
            ast.parse(big_src)
            self.assertNotIn('b64decode', big_src)
            self.assertIn('/kaggle/input', big_src)
            self.assertIn('shutil.copyfile', big_src)
            self.assertIn(big_digest, big_src)

            big_meta = json.loads((big_dir / 'kernel-metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(big_meta['title'], 'Custom Big Title')
            self.assertTrue(big_meta['is_private'])
            self.assertEqual(big_meta['dataset_sources'], ['aakashv100/big-bundle'])


if __name__ == '__main__':
    unittest.main()
