"""Sealed receipts, atomic writes and exclusive run lock."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).isoformat()
def seal(row):return dict(row,record_sha256=digest(row))


def verify(row):
    if row.get('record_sha256')!=digest({k:v for k,v in row.items() if k!='record_sha256'}):
        raise ValueError('Receipt checksum differs')
    return row


def write(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    temp.replace(path)


def model_identity(path):
    path=Path(path).expanduser().resolve()
    metadata={p.name:file_hash(p) for p in sorted(path.glob('*.json'))}
    weights={p.name:dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
        for p in sorted(path.iterdir()) if p.is_file() and p.suffix in ('.bin','.safetensors')}
    if not metadata or not weights:raise ValueError('Local model metadata/weights missing: '+str(path))
    return dict(path=str(path),metadata_sha256=metadata,weights_metadata=weights,
        note='Weights bound by size/mtime; full weight content not hashed')


@contextmanager
def lock(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=output/'RUNNING.lock'
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:json.dump(dict(pid=os.getpid(),created_utc=now()),f)
    try:yield
    finally:path.unlink(missing_ok=True)
