"""Download pinned official Dream/DiffuCoder snapshots without loading a model."""
import argparse
import fnmatch
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rider import DEFAULT_MODEL_ROOT
from rider.models.catalog import MODELS

PATTERNS=['*.json','*.py','*.safetensors','tokenizer.*','merges.txt','vocab.*',
          '*.model','chat_template.jinja','LICENSE*','README.md']
RECEIPT='CASTER_V4_MODEL_DOWNLOAD.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def safe(directory,name):
    path=directory/name
    if not path.resolve().is_relative_to(directory.resolve()):raise ValueError('Unsafe checkpoint path: '+name)
    return path


def metadata(directory,spec):
    missing=[]
    for name,expected in spec.get('source_sha256',{}).items():
        path=safe(directory,name)
        if not path.is_file():missing.append(name)
        elif sha(path)!=expected:raise ValueError('Existing pinned checkpoint source differs; refusing overwrite: '+str(path))
    return missing


def valid_receipt(directory,spec,full=False):
    path=directory/RECEIPT
    if not path.is_file():return False
    receipt=load(path)
    if (receipt.get('repo_id'),receipt.get('revision'))!=(spec['repo_id'],spec['revision']):
        raise ValueError('Existing model-download receipt differs; use a separate model path')
    if metadata(directory,spec):return False
    for name,record in receipt['files'].items():
        f=safe(directory,name)
        if not f.is_file() or f.stat().st_size!=record['bytes']:return False
        if f.suffix!='.safetensors' or full or f.stat().st_mtime_ns!=record['mtime_ns']:
            if sha(f)!=record['sha256']:raise ValueError('Saved checkpoint file content differs: '+str(f))
    return bool(receipt['files']) and any(name.endswith('.safetensors') for name in receipt['files'])


def get_field(value,name,default=None):
    return value.get(name,default) if isinstance(value,dict) else getattr(value,name,default)


def download(name,directory,verify_weights=False,offline=False):
    spec=MODELS[name]
    if name=='llada':
        if not (directory/'config.json').is_file() or not list(directory.glob('*.safetensors')):
            raise FileNotFoundError('Restore the original LLaDA checkpoint at '+str(directory)+'; this tool never substitutes an unpinned latest revision')
        print('SKIP existing LLaDA; original checkpoint/model metadata untouched:',directory,flush=True)
        return
    metadata(directory,spec)
    if valid_receipt(directory,spec,full=verify_weights):
        print('SKIP verified pinned',name,spec['revision'],directory,flush=True);return
    if offline:raise RuntimeError('No complete matching download receipt; rerun without --offline to download/verify the pinned checkpoint')
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi().model_info(spec['repo_id'],revision=spec['revision'],files_metadata=True)
    if info.sha!=spec['revision']:raise ValueError('Hub resolved a different model revision')
    weights={entry.rfilename:entry for entry in info.siblings if entry.rfilename.endswith('.safetensors')}
    if not weights:raise ValueError('Pinned model has no safetensors checkpoint')
    for file,entry in weights.items():
        path=safe(directory,file);size=get_field(entry,'size') or get_field(get_field(entry,'lfs',{}),'size')
        if path.exists() and size is not None and path.stat().st_size!=size:
            raise ValueError('Existing complete filename has wrong size; retained for inspection: '+str(path))
    directory.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=spec['repo_id'],revision=spec['revision'],local_dir=str(directory),allow_patterns=PATTERNS)
    if metadata(directory,spec):raise ValueError('Pinned model source is incomplete after download')
    index=directory/'model.safetensors.index.json'
    if index.is_file():
        required=set(load(index)['weight_map'].values())
        if not required<=set(weights):raise ValueError('Checkpoint index lists unknown weight shards')
    else:required=set(weights)
    files={}
    downloaded=[entry.rfilename for entry in info.siblings
                if any(fnmatch.fnmatch(entry.rfilename,pattern) for pattern in PATTERNS)]
    for relative in sorted(downloaded):
        path=safe(directory,relative)
        if not path.is_file():raise ValueError('Pinned inference asset is missing: '+relative)
        actual=sha(path)
        if relative in weights:
            entry=weights[relative];lfs=get_field(entry,'lfs',{})
            expected=get_field(lfs,'sha256')
            size=get_field(entry,'size') or get_field(lfs,'size')
            if size is not None and path.stat().st_size!=size:raise ValueError('Weight shard size differs: '+relative)
            if not expected or actual!=expected:raise ValueError('Weight shard LFS SHA256 differs/unavailable: '+relative)
        files[relative]=dict(bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,sha256=actual)
    if not required<=set(files):raise ValueError('Missing weight shards after download')
    receipt=dict(repo_id=spec['repo_id'],revision=spec['revision'],downloaded_utc=datetime.now(timezone.utc).isoformat(),
        files=files,all_weight_lfs_sha256_verified=True,source_sha256=spec['source_sha256'],
        note='Repeat check uses sizes/mtimes for weights unless --verify-weights; small sources always hashed')
    tmp=directory/(RECEIPT+'.tmp');tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(directory/RECEIPT)
    print('READY',name,spec['revision'],sum(x['bytes'] for x in files.values()),'bytes',directory,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=MODELS,default=['dream','diffucoder'])
    p.add_argument('--root',type=Path,default=DEFAULT_MODEL_ROOT)
    p.add_argument('--model-path',action='append',default=[],metavar='MODEL=PATH')
    p.add_argument('--verify-weights',action='store_true',help='Rehash all saved weight shards even when sizes/mtimes match')
    p.add_argument('--offline',action='store_true',help='Validate an existing receipt without network')
    p.add_argument('--plan',action='store_true',help='Print pinned repos and paths without network or downloads')
    args=p.parse_args(argv);overrides={}
    for value in args.model_path:
        if '=' not in value:p.error('Use MODEL=PATH')
        model,path=value.split('=',1)
        if model not in MODELS or model in overrides:p.error('Unknown/duplicate model override: '+model)
        overrides[model]=Path(path).expanduser().absolute()
    for name in dict.fromkeys(args.models):
        spec=MODELS[name];directory=overrides.get(name,args.root.expanduser().resolve()/spec['directory'])
        if args.plan:print(json.dumps(dict(model=name,repo_id=spec['repo_id'],revision=spec['revision'],path=str(directory),model_loaded=False)))
        else:download(name,directory,args.verify_weights,args.offline)


if __name__=='__main__':main()
