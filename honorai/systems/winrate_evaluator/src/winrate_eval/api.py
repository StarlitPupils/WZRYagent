"""Loopback HTTP API, independently deployable from collection and control."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hmac,json,threading
from urllib.parse import urlsplit,parse_qs
from .contracts import strict_json
from .engine import StreamConflict

MAX_BODY=256*1024

def make_server(engine,port=18889,*,shutdown_token=None,instance_id=None):
    slots=threading.BoundedSemaphore(8)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,value):
            raw=json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Connection','close');self.end_headers();self.wfile.write(raw)
        def allowed(self):
            allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            return self.headers.get('Host') in allowed and self.headers.get('Origin') in (None,*('http://'+x for x in allowed))
        def do_GET(self):
            if not self.allowed():return self.reply(403,{'error':'loopback_host_origin_required'})
            url=urlsplit(self.path);query=parse_qs(url.query)
            if url.path in ('/','/health'):return self.reply(200,dict(instance_id=instance_id,**engine.health()))
            if url.path=='/v1/config':return self.reply(200,dict(config=engine.config,config_fingerprint=engine.config_id))
            if url.path=='/v1/matches':return self.reply(200,{'matches':engine.store.matches() if engine.store else list(engine.states)})
            if url.path in ('/v1/latest','/v1/history','/v1/replay'):
                match=query.get('match_id',[None])[0]
                if not match:return self.reply(400,{'error':'match_id_required'})
                if url.path=='/v1/latest':
                    value=engine.latest(match)
                    return self.reply(200,value) if value else self.reply(404,{'error':'match_not_found'})
                try:
                    limit=int(query.get('limit',['100'])[0])
                    value=(engine.store.replay_entries(match,limit) if url.path=='/v1/replay' else engine.store.history(match,limit)) if engine.store else []
                except (ValueError,TypeError):return self.reply(400,{'error':'invalid_history_limit'})
                return self.reply(200,{'match_id':match,'entries' if url.path=='/v1/replay' else 'reports':value})
            return self.reply(404,{'error':'route_not_found'})
        def do_POST(self):
            if not self.allowed():return self.reply(403,{'error':'loopback_host_origin_required'})
            if urlsplit(self.path).path=='/v1/shutdown':
                if not shutdown_token or not hmac.compare_digest(self.headers.get('X-Evaluator-Token',''),shutdown_token):return self.reply(403,{'error':'owner_token_required'})
                self.reply(202,{'status':'stopping'});threading.Thread(target=self.server.shutdown,daemon=True).start();return
            if urlsplit(self.path).path!='/v1/snapshots':return self.reply(404,{'error':'route_not_found'})
            if not slots.acquire(blocking=False):return self.reply(503,{'error':'inference_capacity_reached'})
            try:
                if self.headers.get('Transfer-Encoding'):return self.reply(400,{'error':'content_length_required'})
                try:size=int(self.headers.get('Content-Length','0'))
                except ValueError:return self.reply(400,{'error':'invalid_content_length'})
                if not 0<size<=MAX_BODY:return self.reply(413,{'error':'snapshot_body_exceeds_256KiB'})
                if self.headers.get('Content-Type','').split(';')[0].strip()!='application/json':return self.reply(415,{'error':'json_required'})
                self.connection.settimeout(3);raw=self.rfile.read(size)
                if len(raw)!=size:return self.reply(400,{'error':'incomplete_snapshot'})
                value=engine.process(strict_json(raw));return self.reply(200,value)
            except StreamConflict as error:return self.reply(409,{'error':'stream_conflict','detail':str(error)})
            except (ValueError,TypeError,KeyError,UnicodeError) as error:return self.reply(400,{'error':'invalid_snapshot','detail':str(error)[:256]})
            except Exception:return self.reply(500,{'error':'evaluation_failed'})
            finally:slots.release()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.daemon_threads=True
    return server

