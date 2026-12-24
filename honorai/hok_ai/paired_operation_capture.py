"""Explicit diagnostic state sidecar for the opt-in local command recorder.

Never start/restart a collector. Never connect while the dashboard owns capture.
RemoteMemory has one owner. The optional state worker exclusively owns this
separate state socket; no second RemoteMemory reader is introduced.
"""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time
import uuid

from .operation_alignment import StateEnvelopeBuilder


def verify_forward(lines, serial, host_port, guest_port):
    matching = [line.split() for line in lines.splitlines() if len(line.split()) == 3 and
                line.split()[1] == f'tcp:{host_port}']
    if matching != [[serial, f'tcp:{host_port}', f'tcp:{guest_port}']]:
        raise ValueError('Paired state port must have one existing ADB forward for this device')


def verify_collector_args(args, pid, guest_port):
    def option(name):
        if args.count(name) != 1:
            return None
        at = args.index(name) + 1
        return args[at] if at < len(args) else None
    if (not args or not args[0].endswith('/game-collector-x86_64') or
            option('--pid') != str(pid) or option('--port') != str(guest_port) or
            option('--layout') != 'sgame-12.1.1.1'):
        raise ValueError('State collector process/port/layout does not match operation reader')


def verify_identity_bundle(payload, pid, start_stat, collector_pid, collector_start_stat, argv):
    """Validate one cat of two proc stat files and collector cmdline.

    starttime identifies a PID generation; checking it before AND after reads
    retains the same protection without four separate ADB round trips.
    """
    try:
        game_stat, collector_stat, cmdline = payload.split('\n', 2)
        for row, expected_pid, expected_start in ((game_stat, pid, start_stat),
                                                 (collector_stat, collector_pid, collector_start_stat)):
            if int(row.split(' (', 1)[0]) != int(expected_pid):
                raise ValueError('Process id changed')
            if row.rsplit(') ', 1)[1].split()[19] != str(expected_start):
                raise ValueError('Process generation changed')
        if cmdline.rstrip('\0').split('\0') != argv:
            raise ValueError('Collector arguments changed')
    except (IndexError, TypeError, AttributeError) as error:
        raise ValueError('Malformed process identity bundle') from error


class PairedStates:
    def __init__(self, root, output, adb, *, serial, pid, start_stat, host_port, guest_port, mode, compact_index=False, player_bindings=False):
        if mode not in ('player', 'spectator'):
            raise ValueError('Paired capture needs explicit player or spectator mode')
        statepath = Path(root) / '.runtime/web-pipeline-control.json'
        if statepath.exists() and json.loads(statepath.read_text(encoding='utf-8')).get('state') != 'stopped':
            raise ValueError('Stop the dashboard pipeline before using the exclusive diagnostic state connection')
        verify_forward(adb('forward', '--list'), serial, host_port, guest_port)
        candidates = []
        for line in adb('shell', 'ps', '-A', '-o', 'PID,ARGS').splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not parts[0].isdigit() or 'game-collector-x86_64' not in parts[1]:
                continue
            argv = adb('shell', 'cat', f'/proc/{parts[0]}/cmdline').rstrip('\0').split('\0')
            try:
                verify_collector_args(argv, pid, guest_port)
            except ValueError:
                continue
            candidates.append((parts[0], argv))
        if len(candidates) != 1:
            raise ValueError('Exactly one matching existing collector is required')
        self.collector_pid, self.argv = candidates[0]
        self.adb = adb
        self.pid, self.start_stat = pid, str(start_stat)
        self.collector_start_stat = self.stat(self.collector_pid)
        if adb('shell', 'pidof', 'com.tencent.tmgp.sgame').strip() != str(pid):
            raise ValueError('Game PID changed before paired capture')
        run_id = uuid.uuid4().hex
        self.context = {'capture_id': run_id, 'host_clock_id': f'paired-capture:{run_id}',
                        'clock_domain': 'host_monotonic_ns', 'serial': serial, 'pid': pid,
                        'start_stat': str(start_stat), 'process_identity_verified': True,
                        'collector_pid': int(self.collector_pid), 'collector_start_stat': self.collector_start_stat,
                        'provenance': 'same_capture_serial_forward_collector_argv_and_process_generation_checks'}
        self.builder = StateEnvelopeBuilder(self.context, mode=mode)
        self.output = Path(output)
        self.host_port = host_port
        self.index = 0
        self.compact_index = compact_index
        self.player_bindings = player_bindings
        self.write_metrics = {'records': 0, 'wire_write_ns': 0, 'envelope_and_json_ns': 0, 'json_bytes': 0}
        self.stack = ExitStack()

    def stat(self, pid):
        return self.adb('shell', 'cat', f'/proc/{pid}/stat').split(') ', 1)[1].split()[19]

    def validate(self):
        payload = self.adb('shell', 'cat', f'/proc/{self.pid}/stat',
                           f'/proc/{self.collector_pid}/stat', f'/proc/{self.collector_pid}/cmdline')
        verify_identity_bundle(payload, self.pid, self.start_stat, self.collector_pid,
                               self.collector_start_stat, self.argv)

    def __enter__(self):
        from .game_stream import GameClient
        self.validate()
        try:
            # A standalone old recorder may own the port even when dashboard
            # state says stopped. Do not take a second connection from it.
            import psutil
            if any(c.status == 'ESTABLISHED' and c.raddr and c.raddr.port == self.host_port and
                   c.raddr.ip in ('127.0.0.1', '::1') for c in psutil.net_connections(kind='tcp')):
                raise ValueError('Collector already has a local consumer; paired diagnostic connection refused')
            self.client = self.stack.enter_context(GameClient('127.0.0.1', self.host_port, readonly_configurations=True))
            self.states = self.stack.enter_context(gzip.open(self.output / 'states.jsonl.gz', 'xt', encoding='utf-8', compresslevel=3))
            self.wires = [self.stack.enter_context((self.output / f'states.{ext}').open('xb'))
                          for ext in ('hks', 'hke', 'hkv', 'hkm')]
            if self.player_bindings:
                self.binding_wire = self.stack.enter_context((self.output / 'states.hpb').open('xb'))
        except BaseException:
            self.stack.close()
            raise
        return self

    def pull_state(self):
        bindings = getattr(self, 'player_bindings', False)
        if bindings:
            from .player_binding_stream import pull_on_client
            before, raw_before = pull_on_client(self.client)
        frame, raws = self.client.pull_with_core(5, include_vision=True, vision_version=5,
                                               bundle=True, include_mechanics=True, mechanics_version=11)
        if bindings:
            after, raw_after = pull_on_client(self.client)
            frame = dict(frame)
            frame['player_binding_observation'] = {'before': before, 'after': after}
            from .snapshot_phase import snapshot_phase_evidence
            frame['snapshot_phase_observation'] = snapshot_phase_evidence(frame)
            from .hero_position_evidence import hero_position_evidence
            frame['hero_position_read_observation'] = hero_position_evidence(frame)
            return frame, raws, (raw_before, raw_after)
        return frame, raws, ()

    def capture(self):
        # Validation brackets the state read. These slow diagnostic checks are
        # intentional; no 40 Hz or low-latency claim is made for this path.
        start = time.monotonic_ns()
        try:
            self.validate()
        except (OSError, ValueError, RuntimeError) as error:
            self.record({}, start, time.monotonic_ns(), error=str(error))
            raise
        start = time.monotonic_ns()
        try:
            frame, raws, binding_raws = self.pull_state()
        except (OSError, ValueError) as error:
            self.record({}, start, time.monotonic_ns(), error=str(error))
            raise
        end = time.monotonic_ns()
        try:
            self.validate()
        except (OSError, ValueError, RuntimeError) as error:
            self.record(frame, start, end, raws=raws, binding_raws=binding_raws, error=str(error))
            raise
        self.record(frame, start, end, raws=raws, binding_raws=binding_raws)

    def capture_burst(self, count=4, *, period_ms=50):
        """Small bounded batch, process identity checked at BOTH batch ends.

        States are staged until the final generation check passes. A failed
        read or generation check marks every staged state unavailable, while
        retaining its bytes. The existing per-frame capture path is unchanged.
        """
        if not 1 <= count <= 8 or not 0 <= period_ms <= 250:
            raise ValueError('Bounded state burst required')
        staged = []
        started = time.monotonic_ns()
        try:
            self.validate()
            for _ in range(count):
                start = time.monotonic_ns()
                frame, raws, binding_raws = self.pull_state()
                end = time.monotonic_ns()
                staged.append((frame, start, end, raws, binding_raws))
                remaining = period_ms / 1000 - (end - start) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
            self.validate()
        except Exception as error:
            for frame, start, end, raws, binding_raws in staged:
                self.record(frame, start, end, raws=raws, binding_raws=binding_raws, error='burst_unverified: ' + str(error))
            last = staged[-1][2] if staged else started
            self.record({}, last, time.monotonic_ns(), error='burst_interrupted: ' + str(error))
            raise
        for frame, start, end, raws, binding_raws in staged:
            self.record(frame, start, end, raws=raws, binding_raws=binding_raws)

    def record(self, frame, start, end, *, error=None, raws=(), binding_raws=()):
        compact = getattr(self, 'compact_index', False)
        if compact and frame and not error and (len(raws) != 4 or any(not raw for raw in raws)):
            raise ValueError('Compact index requires all four complete raw wire channels')
        started = time.perf_counter_ns()
        refs = {}
        for ext, stream, raw in zip(('hks', 'hke', 'hkv', 'hkm'), self.wires, raws):
            refs[ext] = [stream.tell(), len(raw)]
            stream.write(raw)
            stream.flush()
        if binding_raws:
            if len(binding_raws) != 2 or not getattr(self, 'player_bindings', False):
                raise ValueError('Two player-binding snapshots require an owned binding wire')
            for name, raw in zip(('pb_before', 'pb_after'), binding_raws):
                refs[name] = [self.binding_wire.tell(), len(raw)]
                self.binding_wire.write(raw)
            self.binding_wire.flush()
        wire_done = time.perf_counter_ns()
        if compact:
            from .paired_state_index import project_alignment_frame
            frame = project_alignment_frame(frame)
        row = self.builder.wrap(frame, start, end,
                                source_ref={'state_index': self.index, 'wire_ranges': refs}, error=error)
        if compact:
            row['storage'] = {'frame': 'paired-alignment-index-v1', 'full_observation': 'four_raw_wire_channels',
                              'requires_wire_decode_for_model_features': True}
        text = json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
        self.states.write(text)
        self.states.flush()
        finished = time.perf_counter_ns()
        metrics = self.write_metrics
        metrics['records'] += 1
        metrics['wire_write_ns'] += wire_done - started
        metrics['envelope_and_json_ns'] += finished - wire_done
        metrics['json_bytes'] += len(text.encode('utf-8'))
        self.index += 1

    def __exit__(self, *args):
        return self.stack.__exit__(*args)
