"""Lab 8, variant 15. Tools and optional live LangGraph agent."""
import ast, operator, json, time, urllib.request
from pathlib import Path
from datetime import datetime
ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "requests_registry.json"
RATES = {"USD": 41.50, "EUR": 45.10, "PLN": 10.35} # illustrative backup
MODELS = {"llama-3.3-70b-versatile": (.59,.79), "llama-3.1-8b-instant": (.05,.08)}
QUERY = "Перевірити правила декларування генеративного ШІ та вартість передплати $20 на місяць протягом 10 місяців у гривнях."
def search_academic_regulations(query: str) -> str:
    """Find relevant university regulations with page citations."""
    pdf = ROOT / "academic_regulations.pdf"
    if pdf.exists():
        from functools import lru_cache
        db = get_index()
        hits = db.similarity_search_with_score(query, k=3)
        return "\n".join(f"[Стор. {d.metadata['page']+1}] {d.page_content}" for d,s in hits if 1-s>=.5) or "Релевантних положень не знайдено."
    # Offline fixture: real retrieved fragments from Lab 7, not a new vector search.
    if not any(x in query.lower() for x in ("деклар","генератив","використан","штучн")):
        return "Релевантних положень не знайдено."
    rows=json.loads((ROOT/"rag_results.json").read_text(encoding="utf-8"))[0]["sources"]
    return "[Збережені фрагменти Лаб. 7]\n"+"\n".join(f"[Стор. {r['page']}] {r['text']}" for r in rows[:3])
from functools import lru_cache
@lru_cache(maxsize=1)
def get_index():
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    docs=PyPDFLoader(str(ROOT/"academic_regulations.pdf")).load()
    chunks=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=150).split_documents(docs)
    emb=HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",encode_kwargs={"normalize_embeddings":True})
    return Chroma.from_documents(chunks,emb,collection_metadata={"hnsw:space":"cosine"})
def get_live_currency_rate(currency_code: str, simulate_failure: bool=False) -> str:
    """Fetch NBU currency rate, retry twice, then use illustrative backup."""
    code=currency_code.upper().strip()
    if code not in RATES: return "Unsupported currency"
    log=[]
    for attempt in range(1,3):
        try:
            if simulate_failure: raise OSError("simulated outage")
            url=f"https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={code}&json"
            with urllib.request.urlopen(url,timeout=5) as response: row=json.load(response)[0]
            return f"NBU {code}: {float(row['rate']):.4f} UAH; date {row['exchangedate']}"
        except Exception:
            log.append(f"Retry {attempt}/2 failed")
            if attempt==1 and not simulate_failure: time.sleep(1)
    return "; ".join(log)+f"; FALLBACK {code}: {RATES[code]:.2f} UAH (умовний резервний курс, не актуальний курс НБУ)"
def safe_calculator(expression: str) -> str:
    """Evaluate bounded arithmetic without eval."""
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    def walk(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float) and abs(n.value)<=1e9: return n.value
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)): return (-1 if isinstance(n.op,ast.USub) else 1)*walk(n.operand)
        if isinstance(n,ast.BinOp) and type(n.op) in ops:
            v=ops[type(n.op)](walk(n.left),walk(n.right))
            if abs(v)<=1e12: return v
        raise ValueError("Недозволений вираз")
    try:
        if len(expression)>120: raise ValueError("Завеликий вираз")
        return str(round(walk(ast.parse(expression,mode="eval").body),4))
    except Exception as e: return f"Помилка: {e}"
def register_official_request(applicant: str, topic: str, summary: str, *, approved=False, path=REGISTRY) -> str:
    """Write local demo registry only after explicit approval."""
    if not approved: return "HITL: запис заблоковано"
    rows=json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    rows.append(dict(timestamp=datetime.now().isoformat(timespec="seconds"),applicant=applicant,topic=topic,summary=summary))
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8"); tmp.replace(path)
    return f"Запис #{len(rows)} збережено у локальному реєстрі"
def finops(model, inp, out):
    a,b=MODELS[model]; return (inp*a+out*b)/1e6
def build_agent_graph(key, model):
    from langchain_core.tools import tool
    from langchain_groq import ChatGroq
    from langgraph.prebuilt import create_react_agent
    from langgraph.checkpoint.memory import MemorySaver
    @tool
    def register_request(applicant:str,topic:str,summary:str)->str:
        """Register a local request only after graph approval."""
        # Executed only when the UI explicitly resumes the interrupted tools node.
        return register_official_request(applicant,topic,summary,approved=True)
    tools=[tool(search_academic_regulations),tool(get_live_currency_rate),tool(safe_calculator),register_request]
    prompt="Ти університетський агент. Для норм викликай пошук і цитуй сторінки; для валют API, для арифметики калькулятор. Не вигадуй курс, позначай резерв. Реєстрація лише за прямим проханням. На сторонній запит відмов. Стисло пояснюй дії."
    return create_react_agent(ChatGroq(api_key=key,model=model,temperature=0),tools,prompt=prompt,checkpointer=MemorySaver(),interrupt_before=["tools"])
def advance(graph,cfg,initial=None,approve=False):
    events=[]
    if initial is not None or approve:
        events.extend(graph.stream(initial,cfg,stream_mode="values"))
    while True:
        state=graph.get_state(cfg)
        if not state.next: return state,False
        calls=getattr(state.values["messages"][-1],"tool_calls",[])
        if any(c["name"]=="register_request" for c in calls): return state,True
        if not calls: return state,False
        events.extend(graph.stream(None,cfg,stream_mode="values"))
