"""Start/stop the local dashboard and its builder, with verified process ownership."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch

POINTER = ROOT / '.runtime/current-bot-training.json'
STATE = ROOT / '.runtime/dashboard-service-control.json'
URL = 'http://127.0.0.1:18888/'
ROLES = {'server': ('hok_ai.dashboard_server', '--data', 'server_pid'),
         'builder': ('hok_ai.hero_dashboard', '--output', 'builder_pid')}


@contextmanager
def locked():
    import msvcrt
    path = ROOT / '.runtime/dashboard-service-control.lock'
    with path.open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def owned(process, role, output):
    module, option, _ = ROLES[role]
    try:
        argv = process.cmdline()
        at = argv.index('-m')
        return (argv[at + 1] == module and argv.count(option) == 1 and
                Path(argv[argv.index(option) + 1]).resolve() == output and
                Path(process.cwd()).resolve() == ROOT)
    except (ValueError, IndexError, psutil.Error):
        return False


def owners(role, output):
    matches = [p for p in psutil.process_iter() if owned(p, role, output)]
    # Windows venv python.exe may be a launcher with an identically named
    # Python child. Treat that verified tree as one service.
    ids = {p.pid for p in matches}
    roots = []
    for process in matches:
        try:
            if process.ppid() not in ids:
                roots.append(process)
        except psutil.NoSuchProcess:
            pass
    return roots


def check_http():
    try:
        with urlopen(URL, timeout=1) as response:
            return response.status == 200 and b'<html' in response.read(4096).lower()
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'stop', 'status'))
    parser.add_argument('--open', action='store_true', help='Open browser after readiness check')
    parser.add_argument('--notify-errors', action='store_true')
    args = parser.parse_args()
    with locked():
        runtime = json.loads(POINTER.read_text(encoding='utf-8'))
        output = Path(runtime.get('hero_dashboard', {}).get('output', ROOT / 'runs/hero-dashboard-20261021')).resolve()
        output.mkdir(parents=True, exist_ok=True)
        role_processes = {role: owners(role, output) for role in ROLES}
        if any(len(items) > 1 for items in role_processes.values()):
            raise RuntimeError('Multiple dashboard owners found; inspect processes before retrying')
        if args.action == 'start':
            if not role_processes['server']:
                with socket.socket() as sock:
                    sock.settimeout(.5)
                    if sock.connect_ex(('127.0.0.1', 18888)) == 0:
                        raise RuntimeError('Port 18888 is occupied by another service')
            for role in ROLES:
                if role_processes[role]:
                    continue
                module, option, _ = ROLES[role]
                python = Path('E:/miniconda/python.exe') if role == 'server' else ROOT / '.venv-gpu/Scripts/python.exe'
                if not python.is_file():
                    raise FileNotFoundError(str(python))
                sentinel = output / 'STOP_DASHBOARD_BUILD'
                if role == 'builder' and sentinel.exists():
                    sentinel.rename(output / ('STOP_DASHBOARD_BUILD.ack-' + str(time.time_ns())))
                child = launch([str(python), '-m', module, option, str(output)], output,
                               'shortcut-' + role, cwd=ROOT)
                role_processes[role] = [psutil.Process(child.pid)]
            deadline = time.monotonic() + 15
            while not check_http():
                if not owned(role_processes['server'][0], 'server', output):
                    raise RuntimeError('Dashboard exited; inspect shortcut-server.stderr.log')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Dashboard did not respond within 15 seconds')
                time.sleep(.2)
        elif args.action == 'stop':
            (output / 'STOP_DASHBOARD_BUILD').write_text('dashboard shortcut stop\n', encoding='utf-8')
            for role in ('builder', 'server'):
                targets = []
                for parent in role_processes[role]:
                    try:
                        targets += [p for p in reversed(parent.children(recursive=True)) if owned(p, role, output)]
                        targets.append(parent)
                    except psutil.NoSuchProcess:
                        pass
                for process in targets:
                    try:
                        if not process.is_running():
                            continue
                        generation = process.create_time()
                        if not owned(process, role, output):
                            raise RuntimeError('Dashboard process identity changed during stop')
                        process.terminate(); process.wait(timeout=5)
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.TimeoutExpired:
                        if owned(process, role, output) and process.create_time() == generation:
                            process.kill(); process.wait(timeout=5)
                role_processes[role] = []
        result = {'action': args.action, 'url': URL, 'http_ready': check_http(), 'output': str(output),
                  'processes': {role: [{'pid': p.pid, 'create_time': p.create_time()} for p in items]
                                for role, items in role_processes.items()},
                  'checked_unix_s': time.time(), 'scope': 'dashboard_server_and_dashboard_builder'}
        if args.action != 'status':
            runtime = json.loads(POINTER.read_text(encoding='utf-8'))
            section = runtime.setdefault('hero_dashboard', {})
            for role, (_, _, field) in ROLES.items():
                section[field] = role_processes[role][0].pid if role_processes[role] else None
            section.update(output=str(output), url=URL, website_service_status='running' if args.action == 'start' else 'stopped')
            save(POINTER, runtime)
            save(STATE, result)
        if args.open and args.action == 'start':
            webbrowser.open(URL, new=2)
        if sys.stdout:
            print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        log = ROOT / '.runtime/dashboard-shortcut-errors.log'
        with log.open('a', encoding='utf-8') as stream:
            stream.write(f'\n{time.time()}\n{traceback.format_exc()}')
        if '--notify-errors' in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f'训练看板操作未完成：{error}\n\n日志：{log}', '训练看板', 16)
        elif sys.stderr:
            traceback.print_exc()
        sys.exit(1)
