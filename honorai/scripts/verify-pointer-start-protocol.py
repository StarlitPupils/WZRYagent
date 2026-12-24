"""Android shell protocol fixture: process-local stubs prevent all real input."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--adb',required=True);p.add_argument('--serial',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    # Function overrides exist only in this fixture's sh process. No OS binary
    # changes, game input, second collector connection, or live pointer worker.
    fixture=args.output/'pointer-protocol-stub.sh'
    fixture.write_text('input() { return 0; }\ncmd() { case "$*" in *swipe*) sleep 0.4;; esac; return 0; }\n'+
        (ROOT/'native/bot-pointer.sh').read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    remote='/data/local/tmp/hok-ai-pointer-protocol-stub-'+hashlib.sha256(fixture.read_bytes()).hexdigest()[:12]+'.sh'
    base=[args.adb,'-s',args.serial];flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    subprocess.run([*base,'push',str(fixture),remote],check=True,capture_output=True,timeout=8,creationflags=flags)
    worker=subprocess.Popen([*base,'shell','sh',remote,'0'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,creationflags=flags)
    try:
        rows=[];began=time.monotonic_ns()
        worker.stdin.write(b'D 1 100 200\nM 2 150 230\nS 3 100 200 150 230 400\nQ 4 0 0\n');worker.stdin.flush()
        for _ in range(8):
            line=worker.stdout.readline().decode().strip();rows.append({'line':line,'elapsed_ms':(time.monotonic_ns()-began)/1e6})
        worker.wait(timeout=3)
        expected=['READY','BEGIN 1 DOWN','OK 1 1 DOWN','BEGIN 2 MOVE','OK 2 1 MOVE','BEGIN 3 SWIPE','OK 3 0 SWIPE','OK 4 0 NONE']
        if [r['line'] for r in rows]!=expected:raise AssertionError(rows)
        separation=rows[6]['elapsed_ms']-rows[5]['elapsed_ms']
        if separation<350:raise AssertionError('Begin and completion were not independently timed')
        report={'real_input_executed':False,'input_and_cmd_functions_stubbed_in_fixture_only':True,
            'device_serial':args.serial,'events':rows,'gesture_begin_to_ack_ms':separation,
            'actual_touch_latency_measured':False,'protocol_order_verified':True,'checked_unix_s':time.time()}
        save(args.output/'pointer-start-protocol.json',report);print(json.dumps(report))
    finally:
        if worker.poll() is None:worker.terminate();worker.wait(timeout=3)
        worker.stdin.close();worker.stdout.close();worker.stderr.close()


if __name__=='__main__':main()
