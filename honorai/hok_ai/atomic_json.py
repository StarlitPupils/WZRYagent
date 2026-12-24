"""Atomic JSON publication with bounded retry for Windows reader sharing violations."""
import json
import os
from pathlib import Path
import tempfile
import time


def save(path, value):
    path=Path(path)
    data=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
            prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
        stream.write(data);temporary=Path(stream.name)
    try:
        for attempt,delay in enumerate((.01,.02,.04,.08,.16,.32,.5,0)):
            try:
                os.replace(temporary,path)
                return
            except PermissionError as exc:
                if getattr(exc,'winerror',None) not in (5,32,33) or attempt==7:
                    raise
                time.sleep(delay)
    finally:
        if temporary.exists():temporary.unlink()
