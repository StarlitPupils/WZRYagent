"""Small standard-library SDK for independent collection producers."""
import json
from urllib.parse import urlencode,urlsplit
from urllib.request import Request,urlopen

class EvaluationClient:
    def __init__(self,base_url='http://127.0.0.1:18889',timeout=2):
        parsed=urlsplit(base_url)
        if (parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost') or parsed.username or parsed.password or
                parsed.path not in ('','/') or parsed.query or parsed.fragment or parsed.port is None or not 1<=parsed.port<=65535):raise ValueError('Local evaluator URL required')
        self.base_url=base_url.rstrip('/');self.timeout=timeout
    def submit(self,snapshot):
        raw=json.dumps(snapshot,ensure_ascii=False,allow_nan=False).encode()
        request=Request(self.base_url+'/v1/snapshots',data=raw,headers={'Content-Type':'application/json'},method='POST')
        with urlopen(request,timeout=self.timeout) as response:return json.load(response)
    def latest(self,match_id):
        with urlopen(self.base_url+'/v1/latest?'+urlencode({'match_id':match_id}),timeout=self.timeout) as response:return json.load(response)

