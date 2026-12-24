import os,tempfile,unittest
from pathlib import Path
from hok_ai.agent_processes import run_isolated
from hok_ai.background_touch import DeviceLease


def fixture_agent(config,binding,output,seconds,execute,stop):
    return {'slot':binding['slot_id'],'pid':os.getpid(),'hero':binding['hero_id'],
        'execute':execute,'path':str(output),'stop_initially_set':stop.is_set()}


def crashed_agent(config,binding,output,seconds,execute,stop):
    raise RuntimeError('fixture account failure')


class ProcessAccountTests(unittest.TestCase):
    def test_reported_process_failure_releases_os_device_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);binding={'slot_id':'roam','serial':'127.0.0.1:16416','hero_id':175}
            with self.assertRaisesRegex(RuntimeError,'fixture account failure'):
                run_isolated(crashed_agent,{},[binding],root,1,False,root/'leases')
            with DeviceLease(root/'leases',binding['serial']):pass

    def test_separate_processes_keep_account_bindings_and_small_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);agents=[{'slot_id':'jungle','serial':'127.0.0.1:16512','hero_id':107},
                {'slot_id':'roam','serial':'127.0.0.1:16416','hero_id':175}]
            result=run_isolated(fixture_agent,{},agents,root,1,False,root/'leases')
            self.assertEqual({r['hero'] for r in result},{107,175});self.assertEqual(len({r['pid'] for r in result}),2)
            self.assertTrue(all(r['pid']!=os.getpid() and not r['execute'] and not r['stop_initially_set'] for r in result))
            # Each child released its own lease before returning.
            for binding in agents:
                with DeviceLease(root/'leases',binding['serial']):pass

    def test_existing_device_owner_prevents_child_from_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);binding={'slot_id':'roam','serial':'127.0.0.1:16416','hero_id':175}
            with DeviceLease(root/'leases',binding['serial']):
                with self.assertRaisesRegex(RuntimeError,'Another controller already owns'):
                    run_isolated(fixture_agent,{},[binding],root,1,False,root/'leases')


if __name__=='__main__':unittest.main()
