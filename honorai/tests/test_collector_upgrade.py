import hashlib,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from hok_ai.pipeline_session import configure_collectors,stop_collectors

class CollectorUpgradeTests(unittest.TestCase):
    def template(self,root):
        binary=root/'dist/fixed/game-collector-x86_64';binary.parent.mkdir(parents=True);binary.write_bytes(b'verified test binary')
        return dict(core_effects_version=12,collector_recovery=dict(local_binary='dist/fixed/game-collector-x86_64',binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest()),observer_binding=dict(collector_directory='/data/local/tmp/game-collector-fixed'))

    def test_new_start_uses_pinned_binary_and_relocatable_launcher(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);template=self.template(root);cfg=dict(observation_mode='spectator',observer_binding={})
            with patch('hok_ai.pipeline_session.ROOT',root),patch('hok_ai.pipeline_session.command') as cmd:configure_collectors(cfg,template)
            self.assertEqual(cfg['core_effects_version'],12);self.assertEqual(cfg['mechanics_version'],11)
            self.assertEqual(cfg['observer_binding']['collector_directory'],template['observer_binding']['collector_directory'])
            self.assertTrue(any(str(root/'native/run-game-collector.sh') in call.args for call in cmd.call_args_list))

    def test_wrong_hash_or_external_binary_prevents_adb_writes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);template=self.template(root)
            with patch('hok_ai.pipeline_session.ROOT',root),patch('hok_ai.pipeline_session.command') as cmd:
                template['collector_recovery']['binary_sha256']='0'*64
                with self.assertRaises(RuntimeError):configure_collectors({},template)
                template['collector_recovery']['local_binary']='../game-collector-x86_64'
                with self.assertRaises(ValueError):configure_collectors({},template)
                cmd.assert_not_called()

    def test_basename_argv_is_owned_by_exe_port_and_process_generation(self):
        directory='/data/local/tmp/game-collector-fixed';cfg=dict(observer_binding=dict(serial='local',collector_directory=directory),collector_recovery=dict(guest_port=18768))
        calls=[]
        def command(cfg,b,*args):
            calls.append(args)
            if args==('shell','ps -A -o PID,ARGS'):return '111 game-collector-x86_64\n112 game-collector-x86_64\n333 game-collector-x86_64\n444 game-collector-x86_64'
            if args[1]=='readlink':return ('/data/local/tmp/another' if '/333/' in args[2] else directory)+'/game-collector-x86_64'
            if args[1]=='cat':
                path=args[2];pid=int(path.split('/')[2])
                if path.endswith('/cmdline'):return '\0'.join(['game-collector-x86_64','--pid','1865','--port','18878' if pid==444 else '18768',''])
                tail=['S',str(111 if pid==112 else 1)]+['0']*17+['55'];return f'{pid} (game-collector) '+' '.join(tail)
            return ''
        with patch('hok_ai.pipeline_session.command',side_effect=command):result=stop_collectors([cfg])
        self.assertEqual(result[0]['stopped_pids'],[111]);self.assertEqual([c for c in calls if c[1]=='kill'],[('shell','kill','-15','111')])

    def test_reused_pid_is_not_killed(self):
        cfg=dict(observer_binding=dict(serial='local',collector_directory='/data/local/tmp/game-collector-fixed'))
        reads=0
        def command(cfg,b,*args):
            nonlocal reads
            if args==('shell','ps -A -o PID,ARGS'):return '111 game-collector-x86_64'
            if args[1]=='readlink':return '/data/local/tmp/game-collector-fixed/game-collector-x86_64'
            if args[1]=='kill':self.fail('Reused process must not be killed')
            if args[2].endswith('/cmdline'):return '\0'.join(['game-collector-x86_64','--pid','1865','--port','18768',''])
            reads+=1;return '111 (game-collector) '+' '.join(['S','1']+['0']*17+[str(reads)])
        with patch('hok_ai.pipeline_session.command',side_effect=command):result=stop_collectors([cfg])
        self.assertEqual(result[0]['status'],'device_unavailable');self.assertIn('ownership changed',result[0]['detail'])

if __name__=='__main__':unittest.main()
