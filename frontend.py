import streamlit as st
from pathlib import Path
import time

# import your compiled graph
from backend import app  

st.set_page_config(
    page_title="Codebase Explainer",
    layout="wide",
    page_icon="🧠"
)

# -----------------------------
# UI HEADER
# -----------------------------
st.title("🧠 Codebase Explainer")
st.caption("Understand any repo with LLM-powered code analysis")

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    repo_path = st.text_input(
        "Repository URL or Local Path",
        placeholder="https://github.com/langchain-ai/langchain"
    )

    query = st.text_area(
        "Your Question",
        placeholder="How does retriever work?",
        height=120
    )

    run_button = st.button("🚀 Analyze", use_container_width=True)

    st.divider()

    st.markdown("### 💡 Tips")
    st.markdown("""
- Ask **flow questions** → "How does X work?"
- Ask **location questions** → "Where is X defined?"
- Ask **general questions** → "Explain X"
    """)

# -----------------------------
# MAIN AREA
# -----------------------------
if run_button:

    if not repo_path or not query:
        st.warning("Please provide both repo and query.")
        st.stop()

    # Progress UI
    progress = st.progress(0)
    status = st.empty()

    def update(step, text):
        progress.progress(step)
        status.info(text)

    try:
        start_time = time.time()

        # Step 1
        update(10, "📥 Ingesting repository...")
        
        # Step 2
        update(25, "📦 Indexing code (or loading cache)...")

        # Step 3
        update(45, "🧠 Classifying query...")

        # Step 4
        update(60, "🔍 Retrieving relevant code...")

        # Step 5
        update(80, "🧑‍💻 Generating explanation...")

        result = app.invoke({
            "repo_path": repo_path,
            "query": query
        })

        update(100, "✅ Done!")

        elapsed = round(time.time() - start_time, 2)

        st.success(f"Completed in {elapsed}s")

        # -----------------------------
        # OUTPUT SECTION
        # -----------------------------
        st.divider()

        col1, col2 = st.columns([3, 1])

        with col1:
            st.markdown("## 📄 Answer")
            st.markdown(result["answer"], unsafe_allow_html=True)

        with col2:
            st.markdown("## 🧭 Mode")
            st.info(result.get("mode", "unknown"))

        # -----------------------------
        # DOWNLOAD MARKDOWN
        # -----------------------------
        slug = "_".join(query.lower().split()[:6])
        filename = f"output_{slug}.md"

        if Path(filename).exists():
            with open(filename, "r", encoding="utf-8") as f:
                st.download_button(
                    "📥 Download Markdown",
                    f,
                    file_name=filename,
                    mime="text/markdown"
                )

        # -----------------------------
        # DEBUG PANEL
        # -----------------------------
        with st.expander("🛠 Debug: Retrieved Chunks"):
            chunks = result.get("retrieved_chunks", [])
            if chunks:
                for i, doc in enumerate(chunks):
                    st.markdown(f"### Chunk {i+1}")
                    st.code(doc.page_content[:800])
                    st.caption(doc.metadata.get("file"))
            else:
                st.write("No chunks available")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")