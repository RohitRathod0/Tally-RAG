"""Streamlit chat UI. Run: streamlit run src/tally_rag/ui.py"""
import streamlit as st

from tally_rag.pipeline import answer
from tally_rag.retrieve import get_retriever

st.set_page_config(page_title="TallyPrime Assistant", page_icon="📒")
st.title("TallyPrime Assistant")
st.caption("Answers come only from the TallyPrime study guides and manuals, with page citations.")


@st.cache_resource(show_spinner="Loading models and indexes...")
def retriever():
    return get_retriever()


def _pages(d: dict) -> str:
    return f"p.{d['page_start']}" if d["page_start"] == d["page_end"] else f"pp.{d['page_start']}-{d['page_end']}"


def render(res: dict) -> None:
    st.markdown(res["answer"])
    if res.get("error"):
        return
    if res["citations"]:
        st.markdown(" ".join(
            f":blue-background[**[{c['n']}]** {c['title']}, {_pages(c)}]" for c in res["citations"]))
    with st.expander(f"Sources ({len(res['chunks'])} retrieved, {res['latency_ms']} ms)"):
        for i, c in enumerate(res["chunks"], start=1):
            s = c["scores"]
            st.markdown(f"**[{i}] {c['title']}**, {_pages(c)} · _{c['section']}_  \n"
                        f"rerank `{s['rerank']:+.2f}` · final `{s['final']:+.2f}`")
            st.caption(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))


if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        render(msg["res"]) if msg["role"] == "assistant" else st.markdown(msg["text"])

if q := st.chat_input("Ask a TallyPrime question, e.g. How do I create a GST sales voucher?"):
    st.session_state.history.append({"role": "user", "text": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            try:
                res = answer(q, retriever=retriever())
            except RuntimeError as e:
                res = {"answer": f"⚠️ {e}", "error": True}
        render(res)
    st.session_state.history.append({"role": "assistant", "res": res})
