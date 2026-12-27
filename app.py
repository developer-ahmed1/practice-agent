"""Streamlit user interface. Run with: streamlit run app.py"""
import io
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from markdown_pdf import MarkdownPdf, Section

from agent import run_research

st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;600&family=Newsreader:opsz,wght@6..72,500&display=swap');
.stApp { font-family: 'Figtree', sans-serif; }
.hero { background:#14213D; color:#fff; padding:2.2rem 2rem; border-radius:20px 20px 4px 20px; margin-bottom:1.5rem; }
.hero h1 { font-family:'Newsreader', serif; color:#fff; font-size:clamp(2rem,6vw,3.2rem); line-height:1.1; padding:0; }
.hero p { margin:.8rem 0 0; color:#C9D4F0; max-width:32rem; }
.hero span { display:block; width:72px; height:8px; background:#FFD84D; margin-top:1.2rem; }
h1, h2, h3 { font-family:'Newsreader', serif !important; }
</style>
<div class="hero">
  <h1>Research Desk</h1>
  <p>Give me a topic. I’ll search the web, read what I find and write you a report with sources.</p>
  <span></span>
</div>
""", unsafe_allow_html=True)


def saved_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except FileNotFoundError:
        return ""


@st.cache_data
def make_pdf(report: str) -> bytes:
    """Turn the Markdown report into a PDF file."""
    pdf = MarkdownPdf(toc_level=0)
    pdf.add_section(Section(report, toc=False),
                    user_css="body {font-family: sans-serif;} table, th, td "
                             "{border: 1px solid #999; border-collapse: collapse; padding: 4px;}")
    buffer = io.BytesIO()
    pdf.save_bytes(buffer)
    return buffer.getvalue()


def use_example(text: str):
    st.session_state.topic = text


with st.sidebar:
    st.header("Settings")
    api_key = saved_key()
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password",
                                help="Get a free key at aistudio.google.com")
    depth = st.slider("Number of searches", 2, 8, 4,
                      help="More searches give more detail but take longer.")

topic = st.text_area("What should I research?", key="topic", height=100,
                     placeholder="Example: How is AI changing farming in Pakistan?")

examples = ["AI in healthcare", "Future of solar energy", "Remote work trends"]
for column, example in zip(st.columns(3), examples):
    column.button(example, on_click=use_example, args=(example,), use_container_width=True)

if st.button("Write my report", type="primary", use_container_width=True):
    if not api_key:
        st.warning("Add your Gemini API key in the sidebar (top-left arrow on mobile).")
    elif not topic.strip():
        st.warning("Type a topic first, or pick one of the examples.")
    else:
        activity, sources = [], {}
        with st.status("Researching your topic…", expanded=True) as status:
            # The agent runs in the background so we can show its searches live
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(run_research, topic.strip(), api_key, depth, activity, sources)
                shown = 0
                while not job.done() or shown < len(activity):
                    while shown < len(activity):
                        st.text(f"🔎 Searched: {activity[shown]}")
                        shown += 1
                    time.sleep(0.3)
            try:
                st.session_state.result = (topic.strip(), job.result(), sources)
                status.update(label="Your report is ready", state="complete", expanded=False)
            except Exception as error:
                status.update(label="The research stopped", state="error")
                st.error("Check your API key, wait a minute if you hit the free limit, "
                         f"then try again.\n\nDetails: {error}")

if "result" in st.session_state:
    title, report, found = st.session_state.result
    report_tab, sources_tab = st.tabs(["Report", f"Pages searched ({len(found)})"])
    with report_tab:
        if not found:
            st.warning("No web results came back, so treat this report as unverified.")
        with st.container(border=True):
            st.markdown(report)
        st.download_button("Download PDF", make_pdf(report), file_name="research_report.pdf",
                           mime="application/pdf", on_click="ignore", use_container_width=True)
    with sources_tab:
        for url, name in found.items():
            st.link_button(name[:90], url, use_container_width=True)
    st.caption("AI can make mistakes. Open the sources to check important facts.")
