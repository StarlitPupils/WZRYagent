"""Offline per-hero request/state/reward audit. Opens no game/device connection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.request_reward_alignment import RequestRewardLedger
from hok_ai.atomic_json import save


def lines(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--commands',type=Path,required=True);p.add_argument('--states',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('New audit directory required')
    proof={str(path.resolve()):digest(path) for path in (a.commands,a.states)}
    def bounded_states():
        for n,row in enumerate(lines(a.states)):
            if n>=20000:raise ValueError('Diagnostic state budget exceeded')
            yield row
    ledger=RequestRewardLedger(bounded_states());a.output.mkdir(parents=True)
    with gzip.open(a.output/'request-reward-links.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as f:
        for n,command in enumerate(lines(a.commands)):
            if n>=1000000:raise ValueError('Diagnostic request budget exceeded')
            row=ledger.observe(command)
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    with gzip.open(a.output/'observed-reward-windows.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as f:
        for row in ledger.rewards.values():f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    if proof!={name:digest(Path(name)) for name in proof}:raise ValueError('Input changed during audit')
    summary=ledger.summary();summary.update(inputs_sha256=proof,
        outputs_sha256={p.name:digest(p) for p in a.output.glob('*.gz')},source_archives_unchanged=True)
    save(a.output/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
