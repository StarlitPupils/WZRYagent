"""Owned background launches with Windows job breakaway and explicit provenance."""
import os
from pathlib import Path
import subprocess
import time
from .atomic_json import save


def launch(command,directory,name,*,cwd):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONIOENCODING':'utf-8'}
    base=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
    breakaway=getattr(subprocess,'CREATE_BREAKAWAY_FROM_JOB',0)
    isolated=False;fallback=None
    with (directory/(name+'.stdout.log')).open('ab') as out,(directory/(name+'.stderr.log')).open('ab') as err:
        kwargs=dict(cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True)
        try:
            process=subprocess.Popen(command,creationflags=base|breakaway,**kwargs);isolated=bool(breakaway)
        except OSError as exc:
            if not breakaway or getattr(exc,'winerror',None)!=5:raise
            fallback='Windows denied job breakaway; independent process group only'
            process=subprocess.Popen(command,creationflags=base,**kwargs)
    save(directory/(name+'.launch.json'),{'pid':process.pid,'command':list(map(str,command)),
        'started_unix_s':time.time(),'windows_job_breakaway_requested':isolated,
        'fallback':fallback,'hidden':True,'stdin_isolated':True})
    return process
