import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from inferbench.core import Request, Result, OpenAIEngine, execute, percentile, sse_events, summarize, workload
from inferbench.cli import main
from inferbench.mock import server


def test_percentile():
    assert percentile([1,2,3,4],50)==2.5
    assert percentile([],95) is None
    assert percentile([7],99)==7


def test_workload():
    a=list(workload(5,10,4,2,seed=6,shared_prefix=.5))
    assert a==list(workload(5,10,4,2,seed=6,shared_prefix=.5))
    assert len({r.prompt.split()[:5].__str__() for r in a})==1
    assert all(x.offset_s<y.offset_s for x,y in zip(a,a[1:]))
    with pytest.raises(ValueError):
        list(workload(0,10,4))


def test_sse():
    assert list(sse_events([b': comment\n',b'data: a\n',b'data: b\n',b'\n',b'data: [DONE]\n']))==['a\nb','[DONE]']


def test_summary():
    a=Result(0,.1,.8,.2,4,10,.5,4)
    b=Result(1,.2,.4,error='failed')
    s=summarize([a,b],2, .3,1)
    assert s['successful']==1 and s['failed']==1
    assert s['output_token_throughput_tps']==2
    assert s['goodput_rps']==.5
    assert a.tpot_s==pytest.approx(.1)
    assert summarize([Result(1,0,.5,.1)],1)['output_token_throughput_tps'] is None


def test_stream():
    fixture=server()
    thread=threading.Thread(target=fixture.serve_forever,daemon=True); thread.start()
    try:
        results,duration=execute(OpenAIEngine(f'http://127.0.0.1:{fixture.server_port}/v1','fixture'),list(workload(8,10,4)),2)
        assert all(r.error is None and r.output_tokens==4 and r.chunks==4 for r in results)
        assert all(0<r.ttft_s<=r.latency_s for r in results)
        assert any(r.queue_s>.01 for r in results)
    finally:
        fixture.shutdown(); fixture.server_close(); thread.join()


def test_truncated_stream():
    class Broken(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
    fixture=ThreadingHTTPServer(('127.0.0.1',0),Broken)
    threading.Thread(target=fixture.serve_forever,daemon=True).start()
    try:
        import time
        result=OpenAIEngine(f'http://127.0.0.1:{fixture.server_port}/v1','x').run(Request(0,'x',1),time.monotonic())
        assert 'completion marker' in result.error
    finally:
        fixture.shutdown(); fixture.server_close()


def test_cli(tmp_path):
    paths=[tmp_path/f'{i}.json' for i in (1,2)]
    for i,p in enumerate(paths,1):
        assert main(['run','--requests','4','--max-tokens','2','--warmup','0','--concurrency',str(i),'--output',str(p)])==0
    report=json.loads(paths[0].read_text())
    assert report['source']=='mock_fixture' and report['summary']['successful']==4
    out=tmp_path/'comparison.md'
    assert main(['compare',*map(str,paths),'--output',str(out)])==0
    assert 'mock_fixture' in out.read_text()
    report['source']='live_endpoint'; paths[1].write_text(json.dumps(report))
    with pytest.raises(SystemExit):
        main(['compare',*map(str,paths)])
