import streamlit as st
from backend import app
import time

st.set_page_config(
    page_title="Codebase Chat",
    layout="wide",
    page_icon="🧠"
)

st.title("🧠 Codebase Chat")
st.caption("Chat with any repo")

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "repo_loaded" not in st.session_state:
    st.session_state.repo_loaded = False

if "repo_path" not in st.session_state:
    st.session_state.repo_path = ""

if "repos" not in st.session_state:
    st.session_state.repos = []

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("📦 Repository")

    # Repo switcher
    if st.session_state.repos:
        def format_repo(p):
            return p.split("/")[-1] or p

        selected_repo = st.selectbox(
            "Switch Repo",
            options=st.session_state.repos,
            index=st.session_state.repos.index(st.session_state.repo_path)
            if st.session_state.repo_path in st.session_state.repos else 0,
            format_func=format_repo
        )

        if selected_repo != st.session_state.repo_path:
            st.session_state.repo_path = selected_repo
            st.session_state.repo_loaded = True
            st.session_state.messages = []
            st.success("Switched repo")

    st.divider()

    repo_input = st.text_input(
        "Repo URL or Path",
        placeholder="https://github.com/langchain-ai/langchain"
    )

    if st.button("🚀 Load Repo", use_container_width=True):

        if not repo_input.strip():
            st.warning("Please enter a repo path or URL")
        else:
            st.session_state.repo_path = repo_input
            st.session_state.repo_loaded = False
            st.session_state.messages = []

            try:
                start = time.time()

                # 🔥 Spinner instead of fake progress
                with st.spinner("Cloning and indexing repository..."):
                    app.invoke({
                        "repo_path": repo_input,
                        "query": "Initialize repository",
                        "ready": False
                    })

                st.session_state.repo_loaded = True

                if repo_input not in st.session_state.repos:
                    st.session_state.repos.append(repo_input)

                st.success(f"✅ Repo loaded in {round(time.time()-start,2)}s")

            except Exception as e:
                st.error(f"❌ Failed: {str(e)}")

    if st.session_state.repo_path:
        st.divider()
        st.markdown("### 📍 Current Repo")
        st.code(st.session_state.repo_path)

    if st.button("🧹 Reset Chat"):
        st.session_state.messages = []

# -----------------------------
# CHAT DISPLAY
# -----------------------------
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# -----------------------------
# INPUT
# -----------------------------
user_input = st.chat_input("Ask about the codebase...")

if user_input:

    if not st.session_state.repo_loaded:
        st.warning("⚠️ Load a repository first.")
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):

        try:
            start_time = time.time()

            # 🔥 Spinner instead of progress steps
            with st.spinner("Analyzing codebase..."):
                result = app.invoke({
                    "repo_path": st.session_state.repo_path,
                    "query": user_input,
                    "ready": True
                })

            answer = result.get("answer", "")
            st.markdown(answer)

            elapsed = round(time.time() - start_time, 2)
            st.caption(f"⏱️ {elapsed}s")

            with st.expander("🛠 Debug"):
                st.json({
                    "mode": result.get("mode"),
                    "chunks": len(result.get("retrieved_chunks", []))
                })

        except Exception as e:
            st.error(str(e))
            answer = "Error occurred"

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })