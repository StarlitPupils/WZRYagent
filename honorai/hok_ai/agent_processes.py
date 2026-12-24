"""One process and one device lease per account; frames never cross IPC."""
import multiprocessing
import os,queue,threading,time
from .background_touch import DeviceLease


def _child(runner,config,binding,output,seconds,execute,stop,results,lease_directory,parent_pid):
    def watch_parent():
        import psutil
        try:parent=psutil.Process(parent_pid);created=parent.create_time()
        except psutil.Error:stop.set();return
        while not stop.wait(1):
            try:
                if not parent.is_running() or parent.create_time()!=created:stop.set();return
            except psutil.Error:stop.set();return
    threading.Thread(target=watch_parent,daemon=True).start()
    try:
        with DeviceLease(lease_directory,binding['serial']):
            result=runner(config,binding,output,seconds,execute,stop)
        results.put({'slot':binding['slot_id'],'result':result})
    except BaseException as exc:
        results.put({'slot':binding['slot_id'],'error':f'{type(exc).__name__}: {exc}'});stop.set()


def run_isolated(runner,config,agents,output,seconds,execute,lease_directory):
    context=multiprocessing.get_context('spawn');stop=context.Event();results=context.Queue();children=[];reports=[]
    try:
        for binding in agents:
            process=context.Process(target=_child,args=(runner,config,binding,output/binding['slot_id'],seconds,execute,
                stop,results,lease_directory,os.getpid()),name='honor-'+binding['slot_id'],daemon=True)
            process.start();children.append(process)
        pending={a['slot_id'] for a in agents}
        while pending:
            try:item=results.get(timeout=.5)
            except queue.Empty:
                failed=[p for p in children if p.exitcode not in (None,0) and p.name.removeprefix('honor-') in pending]
                if failed:raise RuntimeError('Account process failed: '+', '.join(p.name for p in failed))
                if all(not p.is_alive() for p in children):raise RuntimeError('Account process exited without a result')
                continue
            pending.discard(item['slot'])
            if 'error' in item:raise RuntimeError(item['slot']+': '+item['error'])
            reports.append(item['result'])
        return reports
    finally:
        stop.set()
        for process in children:process.join(timeout=10)
        for process in children:
            if process.is_alive():process.terminate();process.join(timeout=5)
        results.close();results.join_thread()
