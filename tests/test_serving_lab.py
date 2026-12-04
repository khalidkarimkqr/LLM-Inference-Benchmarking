import json
import threading
from experiments import serving_lab as lab
from inferbench.mock import server


def test_seeded_workload():
    a=lab.requests_for(8,64,42)
    assert a==lab.requests_for(8,64,42)
    assert a!=lab.requests_for(8,64,43)
    assert len({r.prompt for r in a})==8


def test_turing_configuration():
    cmd, env=lab.command_for('vllm','python',lab.MODEL,'revision','7.5')
    assert env['VLLM_USE_V1']=='0' and env['VLLM_ATTENTION_BACKEND']=='XFORMERS'
    assert 'float16' in cmd and '--no-enable-prefix-caching' in cmd
    cmd,_=lab.command_for('sglang','python',lab.MODEL,'revision','7.5')
    assert 'triton' in cmd and '--disable-radix-cache' in cmd


def test_report_on_http_fixture(tmp_path, monkeypatch):
    from inferbench.core import OpenAIEngine
    fixture=server()
    thread=threading.Thread(target=fixture.serve_forever,daemon=True);thread.start()
    try:
        monkeypatch.setattr(lab,'OpenAIEngine',lambda *a,**k: OpenAIEngine(f'http://127.0.0.1:{fixture.server_port}/v1','fixture'))
        monkeypatch.setattr(lab,'query_gpu',lambda:{'used_mib':123,'utilization_percent':42})
        out=tmp_path/'fixture';out.mkdir()
        lab.sweep('fixture', 'fixture',out,[1,2],4,1,4)
        runs=lab.report(tmp_path)
        assert len(runs)==2 and all(r['summary']['successful']==4 for r in runs)
        assert 'peak_used_mib' in (tmp_path/'summary.csv').read_text()
        assert json.loads((out/'c1-rep0.json').read_text())['gpu']['peak_used_mib']==123
    finally:
        fixture.shutdown();fixture.server_close()
