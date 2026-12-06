import os, time, uuid
import streamlit as st
from dotenv import load_dotenv
from agent_engine import *
load_dotenv()
st.set_page_config(page_title="AI Agent — Lab 8",layout="wide")
st.title("Автономний AI-агент університету")
st.caption("Шумко В. М. · ІСТ-41 · Варіант 15")
key=st.sidebar.text_input("Groq API Key",value=os.getenv("GROQ_API_KEY",""),type="password")
model=st.sidebar.selectbox("Модель",list(MODELS))
st.sidebar.caption("Тарифи навчальні; фактичні тарифи перевіряються окремо.")
query=st.text_area("Завдання",QUERY)
if st.button("Виконати",disabled=st.session_state.get("pending",False)):
    if not key: st.error("Введіть API-ключ для живого LLM")
    else:
        try:
            graph=build_agent_graph(key,model)
            cfg={"configurable":{"thread_id":str(uuid.uuid4())},"recursion_limit":12}
            t=time.perf_counter()
            state,pending=advance(graph,cfg,{"messages":[("user",query)]})
            st.session_state.update(graph=graph,cfg=cfg,state=state,pending=pending,elapsed=time.perf_counter()-t,run_model=model)
        except Exception as e: st.error(str(e))
if st.session_state.get("pending"):
    st.warning("HITL: підтвердьте критичну дію")
    st.json(st.session_state.state.values["messages"][-1].tool_calls)
    a,b=st.columns(2)
    if a.button("Підтвердити запис"):
        try:
            t=time.perf_counter()
            state,pending=advance(st.session_state.graph,st.session_state.cfg,approve=True)
            st.session_state.update(state=state,pending=pending,elapsed=st.session_state.elapsed+time.perf_counter()-t)
            st.rerun()
        except Exception as e: st.error(str(e))
    if b.button("Скасувати"):
        for k in ["graph","cfg","state","pending"]: st.session_state.pop(k,None)
        st.rerun()
if "state" in st.session_state:
    from langchain_core.messages import AIMessage, ToolMessage
    msgs=st.session_state.state.values["messages"]
    left,right=st.columns(2)
    with left:
        st.subheader("Відповідь")
        st.write(msgs[-1].content)
        ai=[m for m in msgs if isinstance(m,AIMessage)]
        inp=sum((m.usage_metadata or {}).get("input_tokens",0) for m in ai)
        out=sum((m.usage_metadata or {}).get("output_tokens",0) for m in ai)
        st.info(f"Ітерації: {len(ai)} | Час: {st.session_state.elapsed:.2f} с | Токени: {inp}/{out} | Оцінка: ${finops(st.session_state.run_model,inp,out):.6f}")
    with right:
        st.subheader("Execution Trace")
        for m in msgs:
            if isinstance(m,AIMessage):
                if m.content: st.write(m.content)
                for call in m.tool_calls: st.json(call)
            elif isinstance(m,ToolMessage): st.write(f"Observation ({m.name}):",m.content)
