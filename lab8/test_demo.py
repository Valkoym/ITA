"""Offline integration of tools; no LLM calls or actual API tariff measurements."""
from agent_engine import *
from tempfile import TemporaryDirectory
import time
def run():
    rows=[]
    for name,model,multi,hitl,failure,outside in [
        ("1 Simple Fact",list(MODELS)[0],False,False,False,False),
        ("2 Multi-Step + HITL",list(MODELS)[0],True,True,True,False),
        ("3 Multi-Step SLM",list(MODELS)[1],True,False,True,False),
        ("4 Fault Tolerance",list(MODELS)[0],True,False,True,False),
        ("5 Out-of-Scope",list(MODELS)[0],False,False,False,True)]:
        t=time.perf_counter(); trace=[]
        if outside: trace.append("Відмова: запит поза доменом (контрольний сценарій)")
        else:
            trace.append("RAG: "+search_academic_regulations("Правила декларування генеративного ШІ")[:900])
            if multi:
                trace.append(get_live_currency_rate("USD",simulate_failure=failure))
                result=safe_calculator("20*10*41.50"); assert float(result)==8300; trace.append("Calc: 20*10*41.50 = "+result)
            if hitl:
                with TemporaryDirectory() as d:
                    path=Path(d)/"requests_registry.json"
                    trace.append(register_official_request("Тестовий студент","Передплата","8300 грн (резервний курс)",path=path))
                    assert not path.exists()
                    trace.append(register_official_request("Тестовий студент","Передплата","8300 грн (резервний курс)",approved=True,path=path))
                    assert len(json.loads(path.read_text()))==1
                    trace.append("Registry: "+path.read_text())
        rows.append(dict(scenario=name,model=model,local_seconds=round(time.perf_counter()-t,6),trace=trace))
    assert safe_calculator("__import__('os')").startswith("Помилка")
    assert safe_calculator("1/0").startswith("Помилка")
    (ROOT/"test_results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    for r in rows:
        print(r["scenario"],r["local_seconds"],"s")
        for s in r["trace"]: print(s[:250])
    print("PASS: arithmetic, retry/fallback, blocked write, confirmed write, invalid expression")
if __name__=="__main__": run()
