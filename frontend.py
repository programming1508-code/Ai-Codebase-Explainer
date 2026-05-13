"""
app.py  —  Codebase Chat  (Streamlit)
──────────────────────────────────────
Multi-conversation frontend that calls codebase_chat / chat_store directly.
No FastAPI / HTTP layer required.
"""

import os
import time
import tempfile

import streamlit as st

from backend import (
    load_repo_only,
    run_query,
    new_conversation,
    get_all_conversations,
    get_conversation_messages,
    rename_chat,
    delete_chat,
)
from chat_store import init_db

init_db()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Codebase Chat",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# MINIMAL CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* slim the sidebar a touch */
section[data-testid="stSidebar"] { min-width: 300px; max-width: 340px; }

/* conversation list items */
div[data-testid="stVerticalBlock"] .conv-item {
    border-radius: 6px;
    padding: 4px 8px;
    margin-bottom: 2px;
}

/* active conversation highlight */
.conv-active { background: rgba(255,75,75,0.12); font-weight: 600; }

/* make the delete button red and compact */
button[kind="secondary"].delete-btn { color: #ff4b4b !important; }

/* mode badge */
.mode-badge {
    display: inline-block;
    font-size: 11px;
    padding: 1px 7px;
    border-radius: 10px;
    background: rgba(100,100,100,0.15);
    color: #888;
    margin-left: 6px;
    vertical-align: middle;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "active_conv_id"  : None,   # currently open conversation UUID
        "root_run_tree"   : None,
        "rename_conv_id"  : None,   # which conv is being renamed
        "rename_value"    : "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _set_active(conv_id: str):
    st.session_state.active_conv_id = conv_id
    st.session_state.rename_conv_id = None


def _active_conv():
    """Return the currently active conversation dict, or None."""
    cid = st.session_state.active_conv_id
    if not cid:
        return None
    for c in get_all_conversations():
        if c["id"] == cid:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:

    st.title("💬 Codebase Chat")
    st.divider()

    # ── Load / index a repo ──────────────────────────────────────────────────
    with st.expander("📦 Load repository", expanded=not bool(st.session_state.active_conv_id)):

        source_type = st.radio(
            "Source",
            ["🔗 Git URL", "📁 Local path", "📄 Upload files"],
            index=0,
            label_visibility="collapsed",
        )

        repo_input      = None
        uploaded_files  = None

        if source_type == "🔗 Git URL":
            repo_input = st.text_input("Git URL", placeholder="https://github.com/user/repo")

        elif source_type == "📁 Local path":
            repo_input = st.text_input("Path", placeholder="/home/user/myproject")

        else:
            uploaded_files = st.file_uploader(
                "Upload files",
                type=["py", "js", "ts", "tsx"],
                accept_multiple_files=True,
            )

        if st.button("⚡ Load & index", use_container_width=True):
            try:
                if source_type == "📄 Upload files":
                    if not uploaded_files:
                        st.warning("Please upload at least one file.")
                        st.stop()
                    tmp = tempfile.mkdtemp()
                    for uf in uploaded_files:
                        with open(os.path.join(tmp, uf.name), "wb") as fh:
                            fh.write(uf.getbuffer())
                    path = tmp
                else:
                    if not repo_input:
                        st.warning("Please enter a repo path or URL.")
                        st.stop()
                    path = repo_input

                with st.spinner("Indexing … (first run may take a minute)"):
                    result = load_repo_only(path, parent_run_tree=None)

                conv = result["conversation"]
                _set_active(conv["id"])
                st.success("✅ Indexed! New chat started.")
                if result.get("trace_url"):
                    st.caption(f"[🔍 Indexing trace]({result['trace_url']})")
                st.rerun()

            except Exception as e:
                st.error(str(e))

    st.divider()

    # ── Conversation list ────────────────────────────────────────────────────
    st.markdown("**Conversations**")

    conversations = get_all_conversations()

    if not conversations:
        st.caption("No chats yet — load a repo to start.")

    for conv in conversations:
        cid        = conv["id"]
        is_active  = cid == st.session_state.active_conv_id
        label      = conv["title"]
        repo_short = os.path.basename(conv["repo_path"].rstrip("/")) or conv["repo_path"]

        # ── Rename mode ────────────────────────────────────────────────────
        if st.session_state.rename_conv_id == cid:
            col_inp, col_ok, col_x = st.columns([5, 1, 1])
            with col_inp:
                new_title = st.text_input(
                    "rename", value=conv["title"],
                    key=f"rename_input_{cid}",
                    label_visibility="collapsed",
                )
            with col_ok:
                if st.button("✓", key=f"rename_ok_{cid}"):
                    if new_title.strip():
                        rename_chat(cid, new_title.strip())
                    st.session_state.rename_conv_id = None
                    st.rerun()
            with col_x:
                if st.button("✗", key=f"rename_cancel_{cid}"):
                    st.session_state.rename_conv_id = None
                    st.rerun()

        # ── Normal row ─────────────────────────────────────────────────────
        else:
            col_btn, col_edit, col_del = st.columns([6, 1, 1])

            with col_btn:
                btn_style = "primary" if is_active else "secondary"
                if st.button(
                    f"{'▶ ' if is_active else ''}{label}",
                    key=f"sel_{cid}",
                    use_container_width=True,
                    type=btn_style,
                    help=f"Repo: {repo_short}",
                ):
                    _set_active(cid)
                    st.rerun()

            with col_edit:
                if st.button("✏️", key=f"edit_{cid}", help="Rename"):
                    st.session_state.rename_conv_id = cid
                    st.session_state.rename_value   = conv["title"]
                    st.rerun()

            with col_del:
                if st.button("🗑️", key=f"del_{cid}", help="Delete conversation"):
                    delete_chat(cid)
                    if st.session_state.active_conv_id == cid:
                        remaining = [c for c in conversations if c["id"] != cid]
                        st.session_state.active_conv_id = remaining[0]["id"] if remaining else None
                    st.rerun()

    # ── New chat for same repo ───────────────────────────────────────────────
    active = _active_conv()
    if active:
        st.divider()
        if st.button(f"➕ New chat ({active['title']})", use_container_width=True):
            conv = new_conversation(
                repo_path = active["repo_path"],
                title     = f"Chat {len(conversations) + 1}",
            )
            _set_active(conv["id"])
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────

active = _active_conv()

if active is None:
    st.markdown("## 👈 Load a repository to begin")
    st.caption("Use the sidebar to index a Git URL, a local folder, or uploaded files.")
    st.stop()

# ── Header ───────────────────────────────────────────────────────────────────
repo_display = os.path.basename(active["repo_path"].rstrip("/")) or active["repo_path"]
st.markdown(f"### {active['title']} &nbsp;<small style='color:#888;font-size:14px;'>`{repo_display}`</small>", unsafe_allow_html=True)
st.divider()

# ── Load + display message history ───────────────────────────────────────────
messages = get_conversation_messages(active["id"])

for msg in messages:
    role   = msg["role"]
    avatar = "👤" if role == "user" else "🤖"

    with st.chat_message(role, avatar=avatar):
        st.markdown(msg["content"])

        if role == "assistant" and msg.get("mode"):
            st.markdown(
                f"<span class='mode-badge'>{msg['mode']}</span>",
                unsafe_allow_html=True,
            )

# ── Chat input ───────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask about the codebase…")

if user_input:
    # Render the user bubble immediately
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        status    = st.status("Running pipeline…", expanded=True)
        timer_box = st.empty()
        start     = time.time()
        answer    = ""
        trace_url = None
        mode      = "general"

        try:
            result = run_query(
                repo_path       = active["repo_path"],
                query           = user_input,
                conversation_id = active["id"],
                # parent_run_tree = _ensure_root_trace(),
            )

            answer    = result.get("answer", "")
            trace_url = result.get("trace_url")
            mode      = result.get("mode", "general")

            timer_box.markdown(
                f"<div style='text-align:right;font-size:11px;color:#888;'>"
                f"⏱️ {time.time() - start:.2f}s</div>",
                unsafe_allow_html=True,
            )
            status.update(label="✅ Done", state="complete", expanded=False)
            st.markdown(answer)

            st.markdown(
                f"<span class='mode-badge'>{mode}</span>",
                unsafe_allow_html=True,
            )

            if trace_url:
                st.markdown(
                    f"<small><a href='{trace_url}' target='_blank'>🔍 View trace</a></small>",
                    unsafe_allow_html=True,
                )

        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(str(e))

    # Messages are already persisted by run_query; just rerun to refresh the
    # history display from SQLite so everything stays in sync.
    st.rerun()