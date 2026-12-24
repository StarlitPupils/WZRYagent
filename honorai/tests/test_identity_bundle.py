import unittest
from hok_ai.paired_operation_capture import verify_identity_bundle


def stat(pid, generation, name='game ) with spaces'):
    return f'{pid} ({name}) ' + ' '.join(['S'] + ['0'] * 18 + [str(generation)]) + '\n'


class IdentityBundleTests(unittest.TestCase):
    def verify(self, text):
        verify_identity_bundle(text, 42, '77', '43', '88', ['/collector', '--pid', '42'])

    def test_valid_two_generations_and_exact_argv(self):
        # Avoid Python octal escape in the argv fixture.
        self.verify(stat(42, 77) + stat(43, 88) + '\0'.join(['/collector', '--pid', '42', '']))

    def test_changed_pid_starttime_or_argv_is_rejected(self):
        original = stat(42, 77) + stat(43, 88) + '\0'.join(['/collector', '--pid', '42', ''])
        for text in (original.replace('42 (', '44 ('), original.replace('77\n', '78\n'),
                     original.replace('88\n', '89\n'), original.replace('--pid', '--port')):
            with self.assertRaises(ValueError):
                self.verify(text)

    def test_truncated_or_warning_prefixed_bundle_rejected(self):
        for text in ('', stat(42, 77), 'warning\n' + stat(42, 77) + stat(43, 88)):
            with self.assertRaises(ValueError):
                self.verify(text)
