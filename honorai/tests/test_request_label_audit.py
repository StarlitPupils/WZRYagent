from copy import deepcopy
import unittest
from hok_ai.request_label_audit import RequestLabelAudit


def pair():
    command=dict(source_snapshot_sha256='hash',source_command_index=1,class_name='Move',frame_number_raw=10,
        command_context={'pid':1},observed_clock_scope=[1,2],read_stability_verified=True,code_fingerprints_verified=True,
        kind='move_direction',decode_status='decoded_declared_fields',fields={'degree_raw':23})
    ledger=dict(request_id='r',request_provenance={k:command[k] for k in ('source_snapshot_sha256','source_command_index','class_name',
        'frame_number_raw','command_context','observed_clock_scope')},state_link_verified=True,
        alignment=dict(per_command_state_frame_aligned=True,controlled_actor_observed_in_command_frame=True,
            actor_identity=[1,2,175,1],game_tick_interval_ms=[600,660],match_id='m'))
    return command,ledger


class RequestLabelTests(unittest.TestCase):
    def test_positive_request_fields_do_not_become_execution_geometry_or_negative_labels(self):
        command,ledger=pair();before=deepcopy((command,ledger));audit=RequestLabelAudit();r=audit.observe(command,ledger)
        self.assertTrue(r['evidence_masks']['request_kind']);self.assertTrue(r['evidence_masks']['direction_raw'])
        for key in ('world_direction','engine_execution','actual_hit','negative_or_noop'):self.assertFalse(r['evidence_masks'][key])
        self.assertFalse(r['training_enabled']);self.assertEqual((command,ledger),before)
        self.assertEqual(audit.summary()['by_hero']['175']['request_kind_evidence'],1)

    def test_stale_roster_owner_and_future_commands_stay_unknown(self):
        for linked,observed in ((False,True),(True,False)):
            command,ledger=pair();ledger['state_link_verified']=linked
            ledger['alignment']['controlled_actor_observed_in_command_frame']=observed
            r=RequestLabelAudit().observe(command,ledger)
            self.assertIsNone(r['actor_identity']);self.assertFalse(r['evidence_masks']['request_kind'])
            self.assertFalse(r['absence_is_noop'])

    def test_unknown_kind_bad_raw_field_and_wrong_provenance_are_not_accepted(self):
        c,l=pair();c.update(kind='unknown',decode_status='unknown')
        self.assertFalse(RequestLabelAudit().observe(c,l)['evidence_masks']['request_kind'])
        c,l=pair();c['fields']['degree_raw']=True
        self.assertFalse(RequestLabelAudit().observe(c,l)['evidence_masks']['direction_raw'])
        c,l=pair();c['source_command_index']=99
        with self.assertRaisesRegex(ValueError,'provenance'):RequestLabelAudit().observe(c,l)
