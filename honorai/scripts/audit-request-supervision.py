"""Audit request supervision fields against hash-checked raw commands and ledger."""
import argparse
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.request_label_audit import RequestLabelAudit


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--commands',type=Path,required=True);p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('New audit output required')
    manifest=json.loads((a.ledger.parent/'summary.json').read_text(encoding='utf-8'))
    inputs={str(path.resolve()):digest(path) for path in (a.commands,a.ledger)}
    if (manifest['inputs_sha256'].get(str(a.commands.resolve()))!=inputs[str(a.commands.resolve())] or
            manifest['outputs_sha256'].get(a.ledger.name)!=inputs[str(a.ledger.resolve())]):
        raise ValueError('Ledger provenance hash check failed')
    a.output.mkdir(parents=True);audit=RequestLabelAudit()
    with gzip.open(a.output/'request-evidence.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as stream:
        for command,ledger in zip_longest(lines(a.commands),lines(a.ledger)):
            if command is None or ledger is None:raise ValueError('Request and ledger counts differ')
            stream.write(json.dumps(audit.observe(command,ledger),separators=(',',':'),allow_nan=False)+'\n')
    if inputs!={name:digest(Path(name)) for name in inputs}:raise ValueError('Input changed during audit')
    result=audit.summary();result.update(input_sha256=inputs,output_sha256=digest(a.output/'request-evidence.jsonl.gz'))
    save(a.output/'summary.json',result)
    print(json.dumps(result['counts']))


if __name__=='__main__':main()
