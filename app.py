import hashlib
import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import records
from html import escape

import streamlit as st

from engine import extract, load_reader
from inputs import read_poster, pdf_text
from poster import refine

st.set_page_config(page_title="Campus Brief · Notice reader", page_icon="🌿", layout="wide")
reader = st.cache_resource(load_reader)


@st.cache_resource
def ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


EXAMPLE = """Design Lab Workshop
The workshop takes place on 12 March. Open to all students.
Register by 5 March using the online form.
Complete the form and upload your portfolio."""
st.markdown("""<style>
.block-container{max-width:1360px;padding-top:5rem;padding-bottom:4rem}
.mast{display:flex;align-items:center;gap:9px;font:700 1.12rem/1.4 Georgia,serif;border-bottom:1px solid #a4aea1;padding-bottom:14px}
.mark{display:inline-grid;place-items:center;width:1.9rem;height:1.9rem;line-height:1;background:#264f40;color:#fff;border-radius:5px}
.kicker,.tag{font:650 .68rem ui-monospace,monospace;letter-spacing:.1em;text-transform:uppercase}
.hero{margin:24px 0 20px;padding:26px 34px;background:#e5ebde;border-left:5px solid #597d5f}
.hero h1{font:normal clamp(2.6rem,5vw,4.6rem)/1 Georgia,serif;color:#183a2b;letter-spacing:-.055em;padding:6px 0 14px}
.hero p{margin:0;color:#425947}
h3{font-family:Georgia,serif!important}
.card{background:#fffefa;border:1px solid #d8ddd1;border-radius:9px;padding:15px 18px;margin:0 0 9px}
.card strong{display:block;font:600 1.06rem Georgia,serif;margin:6px 0}
.card small{color:#516155}.tag{color:#426746}.warning{color:#97591f}
.empty{padding:26px 20px;border:1px dashed #a6b39f;border-radius:10px;color:#516155}
.stButton button{border-radius:7px}textarea{line-height:1.65!important}
</style><div class="mast"><span class="mark">B</span>Campus Brief</div>
<div class="hero"><div class="kicker">Campus notice reader</div><h1>Notice to checklist.</h1>
<p>Find dates, requirements and next steps. Check each detail against the source.</p></div>""", unsafe_allow_html=True)

def render_checklist(report, edits):
    for field, rows in report.items():
        for i, (original, evidence, status) in enumerate(rows):
            key = (field, i)
            value = edits.get(key, original)
            edited = value != original
            badge = "Edited" if edited else status
            title = field if len(rows)==1 else f"{field} · {i+1}"
            excerpt = "Original evidence" if edited else "Evidence"
            quote = f"<small>{excerpt} · {escape(evidence)}</small>" if evidence else ""
            color = "warning" if status=="Review" and not edited else ""
            st.markdown(f'<div class="card"><span class="tag">{title}</span> · <span class="tag {color}">{badge}</span><strong>{escape(value) or "—"}</strong>{quote}</div>',unsafe_allow_html=True)


def show_history():
    st.subheader("Saved checklists")
    entries = records.list_records()
    if not entries:
        st.info("Your generated checklists will appear here.")
        return
    options = {}
    for entry in entries:
        time = datetime.fromisoformat(entry["created"]).astimezone(ZoneInfo("Asia/Hong_Kong"))
        options[entry["id"]] = f"#{entry['id']} · {entry['title']} · {time:%d %b %Y %H:%M} HKT · {entry['mode']}"
    selected = st.selectbox("Choose a record", options.keys(), format_func=options.get)
    row = records.get_record(selected)
    if row is None:
        st.info("This record has been deleted.")
        return
    with st.expander("Original notice text"):
        st.text(row["source"])
    edits = {(field, i): value for field, i, value in json.loads(row["edits"])}
    if edits and st.radio("Version", ["Edited checklist", "Original generation"], horizontal=True) == "Original generation":
        edits = {}
    render_checklist(json.loads(row["report"]), edits)
    with st.expander("Delete this record"):
        confirm = st.checkbox(f"Delete record #{selected} and its saved corrections", key=f"confirm-{selected}")
        if st.button("Delete record", disabled=not confirm, key=f"delete-{selected}"):
            records.delete_record(selected)
            if st.session_state.get("record_id") == selected:
                st.session_state.pop("result", None)
                st.session_state.pop("record_id", None)
                st.session_state.edits = {}
            st.rerun()


page = st.radio("Workspace", ["Notice reader", "Record history"], horizontal=True)
if page == "Record history":
    try:
        show_history()
    except (OSError, sqlite3.Error) as error:
        st.error(f"Could not access local history: {error}")
    st.stop()

left, middle, right = st.columns([1.05,.41,1.1], gap="medium")
with left:
    st.subheader("Source notice")
    mode = st.radio("Input format", ["Text", "Photo", "PDF"], horizontal=True)
    mode = mode or "Text"
    if mode == "Text":
        if st.button("Load example", type="tertiary"):
            st.session_state.notice = EXAMPLE
        source = st.text_area("English notice", key="notice", height=278, max_chars=20000,
                              placeholder="Paste the title and full notice here…")
        identity = ("Text", source)
    else:
        upload = st.file_uploader("Upload a poster" if mode == "Photo" else "Upload a text-based PDF",
                                  type=["png","jpg","jpeg","webp"] if mode == "Photo" else ["pdf"])
        data = upload.getvalue() if upload else b""
        identity = (mode, hashlib.sha256(data).hexdigest())
        source = ""
        if mode == "Photo" and upload:
            st.image(data, width="stretch")
with middle:
    st.space("medium")
    run = st.button("Generate →", type="primary", disabled=not (source.strip() if mode=="Text" else data))
if run:
    try:
        with st.spinner("Reading the notice locally…"):
            if mode == "PDF":
                source = pdf_text(data)
            elif mode == "Photo":
                source, heading = read_poster(data, ocr())
            report = extract(reader(), source)
            if mode == "Photo":
                report = refine(report, source, heading)
        st.session_state.record_id = records.save_record(mode, source, report)
        st.session_state.result = (identity, source, report)
        st.success(f"Saved to record history · #{st.session_state.record_id}")
        st.session_state.edits = {}
        st.session_state.revision = st.session_state.get("revision",0)+1
    except Exception as error:
        st.error(f"Could not process this notice: {error}")

result = st.session_state.get("result")
current = result and result[0] == identity
if current and mode != "Text":
    with left:
        st.text_area("Recognized source text", result[1], disabled=True, height=225)
with right:
    st.subheader("Your checklist")
    if not current:
        st.markdown('<div class="empty">Add a notice and select <b>Generate</b> to see its checklist and supporting sentences.</div>',unsafe_allow_html=True)
    else:
        render_checklist(result[2], st.session_state.edits)
        with st.expander("Review and edit fields"):
            with st.form("corrections"):
                changes = {}
                for field, rows in result[2].items():
                    for i, (original, _, _) in enumerate(rows):
                        key = (field,i)
                        changes[key] = st.text_input(f"{field} {i+1}" if len(rows)>1 else field,
                            value=st.session_state.edits.get(key,original),
                            key=f"edit-{st.session_state.revision}-{field}-{i}")
                if st.form_submit_button("Save corrections"):
                    try:
                        record_id = st.session_state.get("record_id")
                        if record_id and not records.save_edits(record_id, changes):
                            st.error("This record has already been deleted.")
                        else:
                            st.session_state.edits = changes
                            st.rerun()
                    except (OSError, sqlite3.Error) as error:
                        st.error(f"Could not save corrections: {error}")
