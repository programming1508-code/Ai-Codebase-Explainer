import os
import streamlit as st
import time
from backend import app, load_repo_only

st.set_page_config(page_title="Codebase Chat", layout="wide")

st.title("💬 Codebase Chat")

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "repo_loaded" not in st.session_state:
    st.session_state.repo_loaded = False

if "repo_path" not in st.session_state:
    st.session_state.repo_path = ""

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("📦 Repository")

    # ← ADD: Source selector
    source_type = st.radio(
        "Source Type",
        ["🔗 Git URL", "📁 Local Path", "📄 Upload Files"],
        index=0
    )

    # -----------------------------
    # Option 1 — Git URL (existing)
    # -----------------------------
    if source_type == "🔗 Git URL":
        repo_input = st.text_input(
            "Git Repo URL",
            placeholder="https://github.com/user/repo",
            value=st.session_state.repo_path
        )

    # -----------------------------
    # Option 2 — Local Path (existing)
    # -----------------------------
    elif source_type == "📁 Local Path":
        repo_input = st.text_input(
            "Local Repo Path",
            placeholder="/home/user/myproject",
            value=st.session_state.repo_path
        )

    # -----------------------------
    # Option 3 — Upload Files (NEW)
    # -----------------------------
    elif source_type == "📄 Upload Files":
        uploaded_files = st.file_uploader(
            "Upload code files",
            type=["py", "js", "ts", "tsx"],
            accept_multiple_files=True,
            help="Upload .py, .js, .ts, .tsx files"
        )

        if uploaded_files:
            st.info(f"📎 {len(uploaded_files)} file(s) selected")

        repo_input = None  # no path needed for uploads

    # -----------------------------
    # Load Button
    # -----------------------------
    if st.button("Load Repo"):

        # --- Upload Files Flow ---
        if source_type == "📄 Upload Files":
            if not uploaded_files:
                st.warning("Please upload at least one file")
            else:
                with st.spinner("Saving and indexing uploaded files..."):
                    try:
                        # Save uploaded files to a temp directory
                        import tempfile
                        temp_dir = tempfile.mkdtemp()

                        for uploaded_file in uploaded_files:
                            file_path = os.path.join(temp_dir, uploaded_file.name)
                            with open(file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())

                        # Use temp dir as repo path
                        st.session_state.repo_path = temp_dir
                        st.session_state.repo_loaded = False
                        st.session_state.messages = []

                        load_repo_only(temp_dir)
                        st.session_state.repo_loaded = True
                        st.success(f"✅ {len(uploaded_files)} file(s) indexed!")

                    except Exception as e:
                        st.session_state.repo_loaded = False
                        st.error(f"❌ Failed to index files: {str(e)}")

        # --- Git URL / Local Path Flow ---
        else:
            if not repo_input or not repo_input.strip():
                st.warning("Please enter a repo path or URL")
            else:
                st.session_state.repo_path = repo_input
                st.session_state.repo_loaded = False
                st.session_state.messages = []

                with st.spinner("Cloning & indexing repository..."):
                    try:
                        load_repo_only(repo_input)
                        st.session_state.repo_loaded = True
                        st.success("✅ Repository loaded and indexed successfully!")
                    except Exception as e:
                        st.session_state.repo_loaded = False
                        st.error(f"❌ Failed to load repo: {str(e)}")

    if st.session_state.repo_loaded:
        st.success("✅ Repo ready for questions")

    if st.button("Reset Chat"):
        st.session_state.messages = []

# -----------------------------
# DISPLAY CHAT
# -----------------------------
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"

    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# -----------------------------
# INPUT BOX
# -----------------------------
user_input = st.chat_input("Ask about the codebase...")

if user_input:

    if not st.session_state.repo_loaded:
        st.warning("⚠️ Please load a repository first.")
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):

        status = st.status("Running pipeline...", expanded=True)
        progress_box = st.empty()

        # ⏱️ TIMER START
        timer_box = st.empty()
        start_time = time.time()

        current_state = {}

        inputs = {
            "repo_path": st.session_state.repo_path,
            "query": user_input,
            "ready": True
        }

        answer = ""
        final_state = {}

        try:
            for step in app.stream(inputs, stream_mode="updates"):
                if not step:
                    continue

                node = next(iter(step))
                node_output = step.get(node)

                status.write(f"➡️ `{node}`")

                if isinstance(node_output, dict):
                    current_state.update(node_output)

                    # ← capture answer as it arrives
                    if "answer" in node_output:
                        answer = node_output["answer"]

                # progress_box.markdown(f"""
                # **Query mode:** {current_state.get("mode", "detecting...")}  
                # **Status:** {"✅ Answer ready" if current_state.get("answer") else "⏳ Processing..."}
                # """)

                elapsed = time.time() - start_time
                timer_box.markdown(
                    f"<div style='text-align: right; font-size: 12px;'>⏱️ {elapsed:.2f}s</div>",
                    unsafe_allow_html=True
                )

            # ⏱️ FINAL TIME
            total_time = time.time() - start_time
            timer_box.markdown(
                f"<div style='text-align: right; font-size: 12px;'>⏱️ Completed in {total_time:.2f}s</div>",
                unsafe_allow_html=True
            )

            status.update(label="✅ Done", state="complete", expanded=False)

            st.markdown(answer)

        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(str(e))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })