import argparse,json,os,secrets,sys,time,uuid
from pathlib import Path
from .contracts import strict_json
from .engine import EvaluationEngine
from .storage import HistoryStore
from .api import make_server
from .evaluation import probability_metrics

def main():
    parser=argparse.ArgumentParser(description='独立多维实时胜率评估框架；默认等待维度与模型')
    sub=parser.add_subparsers(dest='command',required=True)
    serve=sub.add_parser('serve');serve.add_argument('--config',type=Path,required=True);serve.add_argument('--data',type=Path,required=True);serve.add_argument('--port',type=int,default=18889)
    replay=sub.add_parser('replay');replay.add_argument('--config',type=Path,required=True);replay.add_argument('--input',type=Path,required=True);replay.add_argument('--output',type=Path,required=True)
    stop=sub.add_parser('stop');stop.add_argument('--data',type=Path,required=True)
    export=sub.add_parser('export');export.add_argument('--data',type=Path,required=True);export.add_argument('--match-id',required=True);export.add_argument('--output',type=Path,required=True)
    evaluate=sub.add_parser('evaluate');evaluate.add_argument('--input',type=Path,required=True);evaluate.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='export':
        import sqlite3
        database=(args.data/'history.sqlite3').resolve()
        connection=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
        try:
            count=0
            with args.output.open('x',encoding='utf-8') as target:
                for raw,at in connection.execute('SELECT snapshot,at_ms FROM history WHERE match_id=? AND snapshot IS NOT NULL ORDER BY id',(args.match_id,)):
                    target.write(json.dumps(dict(schema='winrate.replay-entry.v1',snapshot=strict_json(raw),evaluated_at_ms=at),ensure_ascii=False,allow_nan=False)+'\n');count+=1
            print(json.dumps(dict(entries=count,output=str(args.output))))
        finally:connection.close()
        return
    if args.command=='stop':
        from urllib.request import urlopen,Request
        owner=strict_json((args.data/'owner.json').read_text(encoding='utf-8'))
        if owner.get('status')=='stopped':print(json.dumps({'status':'already_stopped'}));return
        port=owner['port']
        if type(port) is not int or not 1<=port<=65535:raise ValueError('Invalid recorded evaluator port')
        url=f'http://127.0.0.1:{port}'
        with urlopen(url+'/health',timeout=3) as response:health=json.load(response)
        if health.get('schema')!='winrate.health.v1' or health.get('instance_id')!=owner['instance_id']:raise ValueError('Port ownership changed; no shutdown sent')
        request=Request(url+'/v1/shutdown',data=b'{}',headers={'X-Evaluator-Token':owner['shutdown_token']},method='POST')
        with urlopen(request,timeout=3) as response:result=json.load(response)
        print(json.dumps(result));return
    if args.command=='evaluate':
        with args.input.open(encoding='utf-8') as stream:report=probability_metrics(strict_json(line) for line in stream if line.strip())
        with args.output.open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        print(json.dumps(report));return
    config=strict_json(args.config.read_text(encoding='utf-8'))
    if args.command=='replay':
        if args.output.resolve()==args.input.resolve():raise ValueError('Output cannot overwrite input')
        engine=EvaluationEngine(config);count=0;args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.input.open(encoding='utf-8') as source,args.output.open('x',encoding='utf-8') as target:
            for line in source:
                if not line.strip():continue
                entry=strict_json(line)
                if entry.get('schema')=='winrate.replay-entry.v1':report=engine.process(entry['snapshot'],now_ms=entry['evaluated_at_ms'],replay=True)
                else:report=engine.process(entry,replay=True)
                target.write(json.dumps(report,ensure_ascii=False,allow_nan=False)+'\n');count+=1
        print(json.dumps(dict(reports=count,output=str(args.output),controls_device=False)));return
    args.data.mkdir(parents=True,exist_ok=True)
    retention=config.get('history',{})
    store=HistoryStore(args.data/'history.sqlite3',maximum_rows=retention.get('maximum_rows',20000),
        history_interval_ms=retention.get('interval_ms',500),maximum_matches=retention.get('maximum_matches',64))
    engine=EvaluationEngine(config,store=store);token=secrets.token_urlsafe(32);instance=uuid.uuid4().hex
    try:server=make_server(engine,args.port,shutdown_token=token,instance_id=instance)
    except BaseException:store.close();raise
    owner=dict(schema='winrate.owner.v1',instance_id=instance,pid=os.getpid(),port=server.server_port,status='running',shutdown_token=token,started_unix_s=time.time())
    def publish_owner(value):
        temporary=args.data/'owner.json.tmp';temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(args.data/'owner.json')
    publish_owner(owner)
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.server_port}',**engine.health()),ensure_ascii=False),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        server.server_close();store.close();owner.update(status='stopped',pid=None,stopped_unix_s=time.time());owner.pop('shutdown_token',None);publish_owner(owner)

if __name__=='__main__':main()
