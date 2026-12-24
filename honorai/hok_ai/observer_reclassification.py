"""Explicit, hash-pinned training-use migration; original captures stay immutable."""
import hashlib
import json
from pathlib import Path


def load_receipt(root,reference):
    path=Path(reference['path']).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root/'.runtime'):raise ValueError('Workspace reclassification receipt required')
    raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    if sha!=reference['sha256']:raise ValueError('Reclassification receipt hash changed')
    receipt=json.loads(raw)
    if (receipt.get('schema')!='observer-partition-reclassification-v1' or
            receipt.get('user_authorized') is not True or not receipt.get('authorization_text') or
            receipt.get('from_partition')!='validation' or receipt.get('to_partition')!='train' or
            not isinstance(receipt.get('group'),str) or not receipt['group']):
        raise ValueError('Invalid explicit training-use receipt')
    return {**receipt,'receipt_sha256':sha}


def reclassify_rows(rows,receipt):
    result=[]
    for row in rows:
        if row.get('observation_mode')!='spectator' or row.get('training_split_group')!=receipt['group']:
            result.append(row);continue
        part=row.get('prospective_training_partition')
        if part=='train' and row.get('partition_reclassification_receipt_sha256')==receipt['receipt_sha256']:
            result.append(row);continue
        if part!='validation':raise ValueError('Receipt does not match original row partition')
        result.append({**row,'original_prospective_training_partition':'validation',
            'prospective_training_partition':'train',
            'partition_reclassification_receipt_sha256':receipt['receipt_sha256']})
    return result


def reclassify_registry(rows,registry,receipt):
    matches={r['match_id'] for r in rows if r.get('observation_mode')=='spectator' and
        r.get('training_split_group')==receipt['group']}
    keys=matches|{'spectator-group:'+receipt['group']}
    for key in keys:
        if key in registry and registry[key] not in ('validation','train'):
            raise ValueError('Reclassification conflicts with another partition')
    for key in keys:registry[key]='train'

