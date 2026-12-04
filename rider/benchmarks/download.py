"""Fetch pinned official benchmark data and verify it before storage."""
import gzip
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

from . import CATALOG

DS_REVISION = 'b39aab71da6d23ef8d3cac59a7c5f834516ab334'
GPQA_REVISION = '56686c06f5e19865c153de0fdb11be3890014df7'


def download(url, sha):
    request = urllib.request.Request(url, headers={'User-Agent': 'Rider-benchmark-download'})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Downloaded file SHA-256 differs: {url}')
    return data


def store(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f'Existing file differs: {path}')
        return
    temporary = path.with_suffix(path.suffix + '.download.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def download_snapshot(name, path):
    if name == 'ds1000':
        url = f'https://raw.githubusercontent.com/xlang-ai/DS-1000/{DS_REVISION}/data/ds1000.jsonl.gz'
        data = gzip.decompress(download(url, 'e8c6daa9d7223976bce0296644f3933f78d7f47830669ff05cd61da62c6ba9b3'))
    elif name == 'gpqa':
        url = f'https://raw.githubusercontent.com/idavidrein/gpqa/{GPQA_REVISION}/dataset.zip'
        source = download(url, '461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc')
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            password = b'deserted-untie-orchid'
            data = archive.read('dataset/gpqa_main.csv', pwd=password)
            license_text = archive.read('dataset/license.txt', pwd=password)
        store(path.parent / 'license.txt', license_text)
    else:
        raise ValueError(f'No download source for {name}')
    if hashlib.sha256(data).hexdigest() != CATALOG[name]['snapshot']['sha256']:
        raise ValueError(f'Materialized snapshot SHA-256 differs: {name}')
    store(path, data)
