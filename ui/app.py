import time
import streamlit as st
import requests
from ui.api_client import ask, ask_agent, get_stats, get_history, clear_history, get_health


def _md(text: str) -> str:
    return text.replace("$", r"\$")


_AGENT_LABELS = {
    "rag_agent":            "RAG",
    "sql_agent":            "SQL",
    "comparison_agent":     "Compare",
    "trend_agent":          "Trend",
    "recommendation_agent": "Recommend",
}

_AGENT_DESCRIPTIONS = {
    "rag_agent":            "Searches customer reviews for opinions, sentiment & pros/cons.",
    "sql_agent":            "Queries the database for stats, counts, ratings & product listings.",
    "comparison_agent":     "Compares two or more products side-by-side.",
    "trend_agent":          "Analyzes how ratings or review volumes changed over time.",
    "recommendation_agent": "Recommends the best products based on price, category or use case.",
}

_SMART_EXAMPLES = [
    "What do customers say about noise-cancelling headphones?",
    "Compare Echo Dot vs Fire TV Stick 4K",
    "How have phone ratings changed from 2020 to 2023?",
    "How many reviews are in the Electronics category?",
    "What are the top 5 most reviewed products on Amazon?",
]

_DIRECT_EXAMPLES = {
    "rag":      ["What do customers say about wireless earbuds?",
                 "Pros and cons of mechanical keyboards"],
    "sql":      ["How many verified reviews are in Electronics?",
                 "What is the average rating for laptops?"],
    "compare":  ["Compare Sony WH-1000XM5 vs Bose QuietComfort 45",
                 "Compare iPad vs Samsung Galaxy Tab"],
    "trend":    ["How have laptop ratings changed from 2020 to 2023?",
                 "Show review volume trend for smartphones"],
    "recommend":["Best Bluetooth speakers under $50",
                 "Top rated cameras for beginners"],
}


_MCP_TOOL_LABELS = {
    "query_database": "SQL",
    "search_reviews": "RAG",
}


def show_agent_flow(agents_called: list[str], mcp_tools_called: list[str] | None = None):
    if not agents_called:
        return

    st.markdown("### Agent Workflow")
    st.caption(":blue[■] Supervisor   :orange[■] Agent   :green[■] END   :violet[■] MCP Tool")
    placeholder = st.empty()

    agent_nodes = (
        [":blue[Supervisor]"]
        + [f":orange[{_AGENT_LABELS.get(a, a)}]" for a in agents_called]
        + [":green[END]"]
    )

    for i in range(1, len(agent_nodes) + 1):
        parts = []
        for j, node in enumerate(agent_nodes):
            if j < i:
                parts.append(f"**{node}**")
            else:
                parts.append(f":gray[{node.split('[')[-1].rstrip(']')}]")
        placeholder.markdown("## " + "  →  ".join(parts))
        time.sleep(0.5)

    if mcp_tools_called:
        st.markdown(
            "**MCP tools called:** "
            + "  →  ".join(f"**:violet[{_MCP_TOOL_LABELS.get(t, t)}]**" for t in mcp_tools_called)
        )
    st.markdown("")


def answer_card(answer: str, time_taken: float):
    st.markdown(
        f"""
        <div style="
            background:#f0f7ff;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 1.2rem 1.5rem;
            margin-top: 0.5rem;
        ">
        """,
        unsafe_allow_html=True,
    )
    st.markdown(_md(answer))
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption(f"⏱️ {time_taken}s")


st.set_page_config(
    page_title="ReviewIQ",
    page_icon="🔍",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("ReviewIQ")
    st.caption("Multi-agent Amazon review intelligence")

    health = get_health()
    color = "🟢" if health["status"] == "ok" else "🔴"
    st.markdown(f"{color} API: **{health['status']}** | DB: {health['db']} | Chroma: {health['chroma']}")

    st.divider()

    stats = get_stats()
    if stats:
        st.subheader("Dataset")
        col1, col2 = st.columns(2)
        col1.metric("Reviews", f"{stats['total_reviews']:,}")
        col2.metric("Products", f"{stats['total_products']:,}")
        col1.metric("Categories", stats['total_categories'])
        col2.metric("Date Range", f"{stats['date_range_start'][:4]}–{stats['date_range_end'][:4]}")

    st.divider()

    st.subheader("Agents")
    for agent_id, desc in _AGENT_DESCRIPTIONS.items():
        label = _AGENT_LABELS[agent_id]
        st.markdown(f"**:orange[{label}]** — {desc}")

    st.divider()

    st.subheader("Recent Queries")
    history = get_history()
    if history:
        for entry in history[:10]:
            agents_label = " → ".join(
                _AGENT_LABELS.get(a, a) for a in entry["agents_called"]
            ) or "guardrail"
            title = entry['query'][:45] + "..." if len(entry['query']) > 45 else entry['query']
            with st.expander(title):
                preview = entry['answer'][:250] + "..." if len(entry['answer']) > 250 else entry['answer']
                st.markdown(_md(preview))
                st.caption(f":orange[{agents_label}] | {entry['timestamp'][:16]}")
        if st.button("Clear History", use_container_width=True):
            clear_history()
            st.rerun()
    else:
        st.caption("No queries yet.")


# ── Main area ─────────────────────────────────────────────────────────────────

tab1, tab2 = st.tabs(["Smart Ask", "Direct Agents"])


# ── Tab 1: Smart Ask ──────────────────────────────────────────────────────────

with tab1:
    st.header("Ask ReviewIQ")
    st.caption("The supervisor automatically routes your question to the right agent(s).")

    # Example query chips
    st.markdown("**Try an example:**")
    cols = st.columns(len(_SMART_EXAMPLES))
    for col, example in zip(cols, _SMART_EXAMPLES):
        if col.button(example[:35] + "…" if len(example) > 35 else example, key=f"ex_{example[:20]}"):
            st.session_state["smart_query"] = example

    query = st.text_area(
        "Your question",
        placeholder="e.g. What do customers say about Sony noise-cancelling headphones?",
        height=80,
        key="smart_query",
    )

    if st.button("Ask", type="primary", key="smart_ask"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    result = ask(query)

                    if not result.get("guardrail_passed", True):
                        st.warning(result["answer"])
                    else:
                        show_agent_flow(result["agents_called"], result.get("mcp_tools_called", []))
                        answer_card(result["answer"], result["time_taken"])

                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach API. Make sure the FastAPI server is running on port 8001.")
                except Exception as e:
                    st.error(f"Error: {e}")


# ── Tab 2: Direct Agents ──────────────────────────────────────────────────────

with tab2:
    st.header("Direct Agent Query")
    st.caption("Bypass the supervisor and call a specific agent directly.")

    agent_tabs = st.tabs(["RAG", "SQL", "Compare", "Trend", "Recommend"])

    agents = [
        ("rag",       "RAG Agent",        "rag_agent"),
        ("sql",       "SQL Agent",        "sql_agent"),
        ("compare",   "Comparison Agent", "comparison_agent"),
        ("trend",     "Trend Agent",      "trend_agent"),
        ("recommend", "Recommend Agent",  "recommendation_agent"),
    ]

    for i, (agent_key, agent_label, agent_id) in enumerate(agents):
        with agent_tabs[i]:
            st.subheader(agent_label)
            st.caption(_AGENT_DESCRIPTIONS[agent_id])

            # Example chips
            st.markdown("**Try an example:**")
            ex_cols = st.columns(2)
            for col, ex in zip(ex_cols, _DIRECT_EXAMPLES[agent_key]):
                if col.button(ex[:40] + "…" if len(ex) > 40 else ex, key=f"dex_{agent_key}_{ex[:15]}"):
                    st.session_state[f"direct_{agent_key}"] = ex

            q = st.text_area(
                "Query",
                placeholder=_DIRECT_EXAMPLES[agent_key][0],
                height=80,
                key=f"direct_{agent_key}",
            )
            if st.button("Ask", type="primary", key=f"btn_{agent_key}"):
                if not q.strip():
                    st.warning("Please enter a question.")
                else:
                    with st.spinner(f"Calling {agent_label}..."):
                        try:
                            result = ask_agent(agent_key, q)
                            show_agent_flow([agent_id])
                            answer_card(result["answer"], result["time_taken"])
                        except Exception as e:
                            err = str(e)
                            if "400" in err:
                                st.warning(f"Guardrail blocked: {err}")
                            else:
                                st.error(f"Error: {e}")
