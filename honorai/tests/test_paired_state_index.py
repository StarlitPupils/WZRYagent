import copy
import io
import json
import unittest
from hok_ai.operation_alignment import StateEnvelopeBuilder
from hok_ai.paired_operation_capture import PairedStates
from hok_ai.paired_state_index import project_alignment_frame, INDEX_SCHEMA
from hok_ai.shared_command_alignment import SharedCommandStateIndex
from test_operation_alignment import CONTEXT, frame
from test_shared_command_alignment import states, command


class CompactIndexTests(unittest.TestCase):
    def recorder(self, compact=True):
        recorder = object.__new__(PairedStates)
        recorder.compact_index = compact
        recorder.builder = StateEnvelopeBuilder(CONTEXT, mode='spectator')
        recorder.index = 0
        recorder.wires = [io.BytesIO() for _ in range(4)]
        recorder.states = io.StringIO()
        recorder.write_metrics = {'records': 0, 'wire_write_ns': 0, 'envelope_and_json_ns': 0, 'json_bytes': 0}
        return recorder

    def test_projection_preserves_unknown_entities_and_all_identity_clock_fields(self):
        original = frame()
        original['entities'].append({'id': 999, 'kind': 'monsters', 'game_object_id': 50,
                                     'managed_core_sequence': 4, 'presentation_config_id': 9001,
                                     'camp': 0, 'position_raw': [12, 0, 23]})
        original['entities'].append({'id': 0, 'kind': 'unknown'})
        original['source_capture'] = {'recording_epoch': 19}
        original['entities'][0]['effects'] = [dict(blob='huge')]
        before = copy.deepcopy(original)
        projected = project_alignment_frame(original)
        self.assertEqual(original, before)
        self.assertEqual(len(projected['entities']), 4)
        self.assertEqual(projected['entities'][-1], {'id': 0, 'kind': 'unknown'})
        self.assertEqual(projected['entities'][2]['position_raw'], [12, 0, 23])
        self.assertEqual(projected['match_clock'], original['match_clock'])
        self.assertEqual(projected['source_capture'], original['source_capture'])
        self.assertNotIn('effects', projected['entities'][0])
        projected['match_clock']['logic_tick_ms'] = 0
        self.assertEqual(original, before)

    def test_same_alignment_decisions_for_positive_future_unknown_and_target_reuse(self):
        observed = states((10, 12, 15))
        observed[-1]['frame']['entities'][1]['managed_core_sequence'] += 1
        compact = [{**state, 'frame': project_alignment_frame(state['frame'])} for state in observed]
        full_index, compact_index = SharedCommandStateIndex(observed), SharedCommandStateIndex(compact)
        for number in (1, 10, 11, 12, 13, 15, 16, 100):
            self.assertEqual(full_index.align(command(number)), compact_index.align(command(number)))

    def test_compact_writer_keeps_every_wire_byte_and_reference(self):
        recorder = self.recorder()
        originals = (b'full-hks\0', b'full-hke\x01', b'full-hkv\x02', b'full-hkm\x03')
        recorder.record(frame(), 10, 20, raws=originals)
        recorder.record(frame(200), 30, 40, raws=originals)
        rows = [json.loads(line) for line in recorder.states.getvalue().splitlines()]
        for i, (ext, wire, raw) in enumerate(zip(('hks', 'hke', 'hkv', 'hkm'), recorder.wires, originals)):
            self.assertEqual(wire.getvalue(), raw + raw)
            self.assertEqual(rows[0]['source_ref']['wire_ranges'][ext], [0, len(raw)])
            self.assertEqual(rows[1]['source_ref']['wire_ranges'][ext], [len(raw), len(raw)])
        self.assertEqual(rows[0]['frame']['derived_frame_schema'], INDEX_SCHEMA)
        self.assertTrue(rows[0]['storage']['requires_wire_decode_for_model_features'])
        self.assertEqual(recorder.write_metrics['records'], 2)

    def test_compact_refuses_positive_states_without_all_raw_channels(self):
        for raws in ((), (b'a', b'b', b'c'), (b'a', b'b', b'c', b'')):
            recorder = self.recorder()
            with self.assertRaises(ValueError):
                recorder.record(frame(), 10, 20, raws=raws)
            self.assertEqual(recorder.states.getvalue(), '')
            self.assertTrue(all(not wire.getvalue() for wire in recorder.wires))

    def test_default_full_writer_keeps_original_features(self):
        recorder = self.recorder(False)
        original = frame(); original['entities'][0]['skill_features'] = {'damage': 123}
        recorder.record(original, 10, 20, raws=(b'a', b'b', b'c', b'd'))
        saved = json.loads(recorder.states.getvalue())
        self.assertEqual(saved['frame']['entities'][0]['skill_features'], {'damage': 123})
        self.assertNotIn('storage', saved)

    def test_missing_clock_channel_does_not_become_available_after_projection(self):
        original = frame(); original.pop('native_vision_observation')
        for current in (original, project_alignment_frame(original)):
            row = StateEnvelopeBuilder(CONTEXT, mode='spectator').wrap(current, 10, 20)
            self.assertFalse(row['state_available'])

    def test_error_keeps_unknown_without_fabricating_complete_wires(self):
        recorder = self.recorder()
        recorder.record({}, 10, 20, error='disconnected')
        row = json.loads(recorder.states.getvalue())
        self.assertFalse(row['state_available'])
        self.assertEqual(row['source_ref']['wire_ranges'], {})

    def test_optional_binding_channel_keeps_both_raw_packets_and_index_payload(self):
        from test_player_binding_stream import packet
        from hok_ai.player_binding_stream import decode_frame
        recorder = self.recorder()
        recorder.player_bindings = True
        recorder.binding_wire = io.BytesIO()
        before, after = packet(seq=1), packet(seq=6)
        current = frame(); current['player_binding_observation'] = {'before': decode_frame(before), 'after': decode_frame(after)}
        recorder.record(current, 10, 20, raws=(b'a', b'b', b'c', b'd'), binding_raws=(before, after))
        saved = json.loads(recorder.states.getvalue())
        self.assertEqual(recorder.binding_wire.getvalue(), before + after)
        self.assertEqual(saved['source_ref']['wire_ranges']['pb_before'], [0, len(before)])
        self.assertEqual(saved['source_ref']['wire_ranges']['pb_after'], [len(before), len(after)])
        self.assertEqual(saved['frame']['player_binding_observation'], current['player_binding_observation'])

    def test_projected_owner_and_recording_epoch_decisions_match_full_builder(self):
        full = StateEnvelopeBuilder(CONTEXT, mode='player')
        compact = StateEnvelopeBuilder(CONTEXT, mode='player')
        for i, (tick, epoch) in enumerate([(100, 1), (200, 1), (50, 2)]):
            current = frame(tick); current['source_capture'] = {'recording_epoch': epoch}
            a, b = full.wrap(current, i * 10, i * 10 + 5), compact.wrap(project_alignment_frame(current), i * 10, i * 10 + 5)
            self.assertEqual({k: v for k, v in a.items() if k != 'frame'}, {k: v for k, v in b.items() if k != 'frame'})
