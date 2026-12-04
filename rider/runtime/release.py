"""Source bundle verification before any inference or evaluation."""
import os
from pathlib import Path
from .. import ROOT
from .storage import read,file_hash

EXCLUDED={'outputs','__pycache__','.pytest_cache','.git','.test_runs','.venv','.ruff_cache'}
BUNDLE_PATH = Path('configs/source-checksums.json')
LOCAL_ASSETS = {'analysis', 'datasets', 'models', 'results'}


def source_files(root=ROOT):
    root = Path(root)
    files = {}
    for directory, subdirs, names in os.walk(root):
        current = Path(directory)
        relative = current.relative_to(root)
        # Source checks exclude local assets at the checkout root.
        skipped_dirs = EXCLUDED if relative.parts else EXCLUDED | LOCAL_ASSETS
        subdirs[:] = [name for name in subdirs if name not in skipped_dirs]
        for name in names:
            path = current / name
            if (relative / name == BUNDLE_PATH or name in EXCLUDED or name == '.DS_Store'
                    or path.suffix in ('.pyc', '.tmp')):
                continue
            if path.is_file():
                files[(relative / name).as_posix()] = file_hash(path)
    return dict(sorted(files.items()))


def verify_bundle(root=ROOT):
    root=Path(root);expected=read(root / BUNDLE_PATH)
    actual=source_files(root)
    if actual!=expected['files']:
        missing=sorted(set(expected['files'])-set(actual));extra=sorted(set(actual)-set(expected['files']))
        changed=[p for p in expected['files'].keys()&actual.keys() if expected['files'][p]!=actual[p]]
        raise ValueError(f'Bundle mismatch: missing={missing[:8]}, extra={extra[:8]}, changed={changed[:8]}')
    print(f'Bundle verified: {len(actual)} files; no GPU/model loaded.',flush=True)
    return expected
