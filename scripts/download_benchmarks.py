"""Download or verify the canonical Rider benchmark snapshots."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rider import DEFAULT_BENCHMARK_ROOT
from rider.benchmarks import CATALOG, get, names, normalize_name
from rider.benchmarks.download import download_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', nargs='+', required=True, type=normalize_name, choices=names())
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('BENCHMARK_ROOT', DEFAULT_BENCHMARK_ROOT)))
    parser.add_argument('--gpqa-subsets', nargs='+', choices=['main'], default=['main'])
    parser.add_argument('--plan', action='store_true', help='Print snapshot paths without accessing data')
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()

    for name in dict.fromkeys(args.benchmarks):
        path = root / CATALOG[name]['snapshot']['file']
        existing_only = name in ('mbpp', 'livecodebench')
        if args.plan:
            action = 'existing snapshot' if existing_only else 'download or verify'
            print(f'{name}: {path} ({action})')
            continue
        if not path.is_file():
            if existing_only:
                raise FileNotFoundError(f'Copy the canonical {name} snapshot to {path}')
            download_snapshot(name, path)
        result = get(name).load(root)
        print(f'Verified {name}: {len(result["tasks"])} tasks; {path}')


if __name__ == '__main__':
    main()
