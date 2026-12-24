"""Read-only loopback web server for hero training metrics; no game operations."""
import argparse,hashlib,json,mimetypes,time,secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]


def handler(web,data,runtime,archive_only=False):
    from .research_dashboard import ResearchOverview
    overview=ResearchOverview(ROOT,runtime,data)
    from .pipeline_control import PipelineControl
    controller=None if archive_only else PipelineControl(ROOT,runtime)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlsplit(self.path).path
            if archive_only and path=='/api/status':
                return self.respond(200,b'{"archive_only":true}','application/json')
            if archive_only and path=='/api/control':
                return self.respond(403,b'Archive only','text/plain')
            if path=='/api/control':
                host=self.headers.get('Host','')
                if host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'):
                    return self.respond(403,b'Invalid host','text/plain')
                return self.respond(200,json.dumps(controller.status(),ensure_ascii=False).encode(),'application/json; charset=utf-8')
            elif path=='/api/research':
                value=overview.get()
                return self.respond(200,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),'application/json; charset=utf-8')
            elif path=='/api/dashboard':
                target=data/'dashboard.json';ctype='application/json; charset=utf-8'
                if not target.exists():return self.respond(503,b'{"error":"metrics_not_ready"}','application/json')
            elif path=='/api/status':
                try:
                    r=json.loads(runtime.read_text(encoding='utf-8'));source=Path(r['control']['source'])
                    live=json.loads((source/'observer/live-status.json').read_text(encoding='utf-8'))
                    value={'checked_unix_s':time.time(),'capture_status':live['status'],'game_time_s':live.get('game_time_s'),
                        'capture_age_s':time.time()-live['checked_unix_s'],'frames':live['frames'],
                        'control_status':live.get('control_status'),'capture_gaps':live.get('capture_gaps'),
                        'input_transport_blocked':live.get('input_transport_blocked',False),
                        'pipeline_latency':live.get('pipeline_latency'),'latest_pipeline_timing':live.get('latest_pipeline_timing'),
                        'neural_motion_advice':live.get('neural_motion_advice'),
                        'integrity':live.get('capture_integrity',{}).get('status'),
                        'build':json.loads((data/'build-status.json').read_text(encoding='utf-8')) if (data/'build-status.json').exists() else None}
                    return self.respond(200,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),'application/json; charset=utf-8')
                except (OSError,ValueError,KeyError):return self.respond(503,b'{"error":"status_unavailable"}','application/json')
            elif path in ('/','/index.html','/app.js','/research.js','/control.js','/style.css','/favicon.svg'):
                target=web/('index.html' if path=='/' else path[1:]);ctype=mimetypes.guess_type(target.name)[0] or 'text/plain'
                ctype+='; charset=utf-8'
            else:return self.respond(404,b'Not found','text/plain')
            try:raw=target.read_bytes()
            except OSError:return self.respond(404,b'Not found','text/plain')
            if archive_only and target.name=='index.html':
                raw=raw.replace(b'<script src="/control.js" defer></script>',b'')
                raw=raw.replace(b'<section class="control-panel panel"',b'<section hidden class="archive-disabled"')
                raw=raw.replace('让每一次训练，都有据可见'.encode(),'英雄训练档案'.encode())
                raw=raw.replace('模型、数据、英雄表现，在一个地方持续追踪。'.encode(),'只读快照 · 点击左侧「英雄与对局」查看 124 条历史记录。'.encode())
            etag='"'+hashlib.sha256(raw).hexdigest()+'"'
            if self.headers.get('If-None-Match')==etag:
                self.send_response(304);self.send_header('ETag',etag);self.end_headers();return
            return self.respond(200,raw,ctype,etag)

        def do_POST(self):
            if archive_only:return self.respond(403,b'Archive only','text/plain')
            if urlsplit(self.path).path!='/api/control':return self.respond(404,b'Not found','text/plain')
            host=self.headers.get('Host','');origin=self.headers.get('Origin')
            if (host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}') or
                origin is not None and origin!='http://'+host or
                not secrets.compare_digest(self.headers.get('X-Honor-Control-Token',''),controller.token)):
                return self.respond(403,b'Local control verification failed','text/plain')
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.respond(415,b'JSON required','text/plain')
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 1<=size<=512:raise ValueError('Invalid request size')
                value=json.loads(self.rfile.read(size))
                if not isinstance(value,dict) or set(value)!={'action'}:raise ValueError('Invalid command')
                result=controller.request(value['action'])
                return self.respond(202,json.dumps(result,ensure_ascii=False).encode(),'application/json; charset=utf-8')
            except ValueError as exc:return self.respond(400,json.dumps({'error':str(exc)},ensure_ascii=False).encode(),'application/json')
            except RuntimeError as exc:return self.respond(409,json.dumps({'error':str(exc)},ensure_ascii=False).encode(),'application/json')

        def respond(self,status,raw,ctype,etag=None):
            self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(raw)))
            self.send_header('Cache-Control','no-cache');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'self'")
            if etag:self.send_header('ETag',etag)
            self.end_headers();self.wfile.write(raw)

        def log_message(self,*args):pass
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=18888)
    p.add_argument('--archive-only',action='store_true',help='Serve archived statistics without device controls')
    p.add_argument('--web',type=Path,default=ROOT/'sites/hero-training-dashboard/dist')
    p.add_argument('--data',type=Path,default=ROOT/'runs/hero-dashboard-20261021')
    p.add_argument('--runtime',type=Path,default=ROOT/'.runtime/current-bot-training.json');args=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(args.web,args.data,args.runtime,args.archive_only))
    print(f'Local: http://127.0.0.1:{args.port}',flush=True);server.serve_forever()


if __name__=='__main__':main()
