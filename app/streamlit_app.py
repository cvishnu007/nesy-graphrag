import json
import os
import sys

import streamlit as st
import streamlit.components.v1 as components

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(__file__))
from graph_view import graph_html
from src.pipeline.orchestrator import get_neo4j, get_llm
from src.pipeline.review import llm_review
from src.pipeline.contradiction import llm_contradict
from src.pipeline.verdicts import contradiction_verdict
from src.pipeline.hypothesis import llm_hypothesis
from src.pipeline.related_work import related_work
from src.pipeline.query_gate import check_query
from src.storage.chroma_store import get_collection
from src.utils.config import (
    CHROMA_COLLECTION, CONCEPT_SOURCE, CONTRADICTION_CANDIDATE_MODE, DATA_SOURCE, EMBEDDING_MODEL, HYPOTHESIS_GENERATOR,
    NEO4J_ALLOW_RESET,
)
from src.utils.llm_client import llm_runtime_metadata

# ════════════════════════════════════════════════════
# INIT (cached so it only runs once)
# ════════════════════════════════════════════════════
@st.cache_resource
def load_resources():
    driver     = get_neo4j()
    llm_client = get_llm()
    collection = get_collection()
    return driver, llm_client, collection

driver, llm_client, collection = load_resources()
llm_metadata = llm_runtime_metadata()


def graph_stats(driver):
    try:
        with driver.session() as session:
            papers = session.run("MATCH (p:Paper) RETURN count(p) AS c").single()["c"]
            edges = session.run("MATCH (:Paper)-[r:CITES]->(:Paper) RETURN count(r) AS c").single()["c"]
        return papers, edges
    except Exception:
        return "N/A", "N/A"

# ════════════════════════════════════════════════════
# UI
# ════════════════════════════════════════════════════
st.set_page_config(page_title="NeSy-GraphRAG", page_icon="🔬", layout="wide")

st.title("🔬 NeSy-GraphRAG — Research Assistant")
st.caption("Neural + Symbolic Graph Retrieval Augmented Generation")
if NEO4J_ALLOW_RESET:
    st.warning("NEO4J_ALLOW_RESET is true in .env. A graph-loading command could clear the Neo4j database; "
               "set it to false unless you are rebuilding the graph on purpose.")

# ── Sidebar ──────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "Select Mode",
        ["📚 Literature Review", "⚡ Contradiction Detection", "💡 Hypothesis Generation",
         "🔗 Related Work (citation graph)"],
        index=0
    )
    if "review" in mode.lower() or "related" in mode.lower():
        top_k = st.slider("Papers to retrieve", min_value=3, max_value=15, value=10)
    else:
        top_k = st.slider("Candidates to evaluate", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("**Pipeline:**")
    paper_nodes, cites_edges = graph_stats(driver)
    st.markdown(f"- Source: `{DATA_SOURCE}`")
    st.markdown(f"- Chroma collection: `{CHROMA_COLLECTION}` ({collection.count()} vectors)")
    st.markdown(f"- Neo4j: {paper_nodes} papers, {cites_edges} CITES edges")
    st.markdown(f"- LLM: `{llm_metadata['provider']} / {llm_metadata['model']}`")
    st.markdown(f"- Embedding: `{EMBEDDING_MODEL}`")
    st.markdown(f"- Concepts: `{CONCEPT_SOURCE}` · contradiction candidates: `{CONTRADICTION_CANDIDATE_MODE}`"
                f"{'' if CONTRADICTION_CANDIDATE_MODE == 'citation' else ' (experimental)'}")
    st.markdown(f"- Hypothesis generator: `{HYPOTHESIS_GENERATOR}`"
                f"{'' if HYPOTHESIS_GENERATOR == 'ranker' else ' (experimental; rated below vector neighbours)'}")

# ── Main ─────────────────────────────────────────────
query = st.text_input(
    "🔍 Enter your research query",
    placeholder="e.g. graph neural networks for node classification"
)

run = st.button("🚀 Run Query", type="primary")

def show_invalid_query(gate, mode):
    """Stop before any mode runs when the query is not a computer-science research query."""
    st.error(f"**{gate['message']}**")
    counts = {"review": ("Papers", "Claims"), "contradiction": ("Papers", "Contradictions"),
              "hypothesis": ("Papers", "Hypotheses"), "related": ("Suggested papers", "Citations used")}
    labels = next((v for k, v in counts.items() if k in mode.lower()), ("Papers", "Results"))
    left, right = st.columns(2)
    left.metric(labels[0], 0)
    right.metric(labels[1], 0)
    with st.expander("Why was this rejected?"):
        st.markdown(
            f"- Closeness to the corpus (mean similarity of the 5 nearest papers): **{gate['closeness']:.2f}**\n"
            f"- Subject words found: {', '.join(gate['content_words']) or 'none'}\n"
            f"- Recognised technical terms: {', '.join(gate['scientific_terms']) or 'none'}\n\n"
            "Queries pass when they are close to the computer-science papers in the corpus, or "
            "name a recognised technical term. Try, for example:\n"
            "- graph neural networks for fraud detection\n"
            "- LLM-based unit test generation\n"
            "- serverless computing performance and cold starts")
    st.stop()


if run and query:
    with st.spinner("Checking the query..."):
        gate = check_query(query, driver)
    if not gate["valid"]:
        show_invalid_query(gate, mode)

    # ── REVIEW MODE ──────────────────────────────────
    if "review" in mode.lower():
        with st.spinner("Running NeSy retrieval + LLM synthesis..."):
            result = llm_review(llm_client, driver, query, top_k=top_k)

        papers   = result["papers"]
        answer   = result["answer"]
        verified = result["verified"]
        claims = result.get("claims", [])
        unsupported_claims = result.get("unsupported_claims", [])
        provenance = result.get("provenance", {})
        provenance_stats = provenance.get("stats", {})
        parse_errors = provenance.get("parse_errors", [])

        llm_failure = next((e for e in parse_errors if "LLM call failed" in e), None)
        if llm_failure:
            st.error(
                "The language model did not return an answer, so no review was written. "
                "This usually means the PC is short of free memory (RAM) for the local model. "
                "Close other programs and press Run again.\n\n"
                f"Details: {llm_failure.split('LLM call failed:', 1)[-1].strip()}"
            )
        else:
            st.success(
                f"Retrieved {len(papers)} papers — {len(verified)}/{len(papers)} papers verified — "
                f"{len(claims)}/{provenance_stats.get('total_claims', 0)} claims have valid passage references"
            )
            st.markdown("### 📝 Literature Review")
            st.markdown(answer)

        if claims or not llm_failure:
            st.markdown("### Claim Evidence")
        if not claims and not llm_failure:
            st.warning("No claim with a completely valid passage citation set was produced.")
        for index, claim in enumerate(claims, start=1):
            with st.expander(f"Claim {index}: {claim['text'][:90]}"):
                for evidence in claim.get("evidence", []):
                    st.markdown(
                        f"**{evidence['id']} — {evidence['paper_title']}**"
                    )
                    st.write(evidence["text"])

        if unsupported_claims:
            st.warning(
                f"Blocked {len(unsupported_claims)} claim(s) with missing or invalid evidence."
            )
            with st.expander("Unsupported claim audit"):
                for claim in unsupported_claims:
                    st.write(claim.get("text") or "Empty claim")
                    st.caption(
                        ", ".join(claim.get("rejection_reasons", []))
                    )

        if parse_errors and not llm_failure:
            st.warning(f"Detected {len(parse_errors)} structured-output error(s).")
            with st.expander("Parser audit"):
                for error in parse_errors:
                    st.code(error)

        st.markdown("### 📄 Retrieved Papers")
        dropped = set(result.get("context_dropped_paper_ids") or [])
        if dropped:
            st.caption(f"The summary uses the top {len(papers) - len(dropped)} papers; the {len(dropped)} marked "
                       "“not in summary” did not fit the local model's context window.")
        source_badges = {
            "both": "🟢 vector + graph", "neural": "🔵 vector", "symbolic": "🟠 graph",
            "lexical": "🟣 keyword (BM25)",
        }
        for p in papers:
            badge = source_badges.get(p["source"], p["source"])
            if p.get("lexical_support"):
                badge += " + keyword"
            title = (p.get("title") or "Untitled").strip()
            label = f"{badge} · {title[:110]}{'…' if len(title) > 110 else ''} ({p.get('year', '')})"
            if p.get("id") in dropped:
                label += " · not in summary"
            with st.expander(label):
                st.markdown(f"#### {title}")
                st.caption(f"{p.get('year', '')} · {p.get('category') or 'uncategorised'} · "
                           f"fused score {round(p['score'], 3)} · `{p.get('id', '')}`")
                st.markdown(p.get("abstract") or "_No abstract available._")

        # ── METRICS (see docs/EVALUATION_PROTOCOL.md) ──
        stats = provenance_stats
        semantic = result.get("semantic_support", {})
        if stats.get("total_claims"):
            st.markdown("### 📊 Answer Checks")
            columns = st.columns(3 if semantic.get("enabled") else 2)
            columns[0].metric("Valid citations",
                              f"{stats.get('valid_citations', 0)}/{stats.get('total_citations', 0)}",
                              help="Cited passage IDs that exist among the evidence passages given to the model")
            columns[1].metric("Grounded claims",
                              f"{stats.get('grounded_claims', 0)}/{stats.get('total_claims', 0)}",
                              help="Claims whose every citation is valid; the rest are withheld and listed above")
            if semantic.get("enabled"):
                support = semantic.get("stats", {})
                columns[2].metric("Evidence supports claim",
                                  f"{support.get('accepted_claims', 0)}/{support.get('evaluated_claims', 0)}",
                                  help="Local NLI judged the cited passages to support the claim (automated check)")
        sources = {}
        for p in papers:
            sources[p["source"]] = sources.get(p["source"], 0) + 1
        st.caption("Retrieval sources: " + ", ".join(
            f"{source_badges.get(k, k)} × {v}" for k, v in sorted(sources.items())))

    # ── CONTRADICTION MODE ────────────────────────────
    elif "contradiction" in mode.lower():
        with st.spinner("Running contradiction detection pipeline..."):
            result = llm_contradict(llm_client, driver, query, top_k=top_k)

        contradictions = result.get("contradictions", [])
        st.info(f"Evaluated {len(contradictions)} contradiction candidate pairs")

        if not contradictions:
            st.warning("No contradiction candidates found for this query.")
        else:
            for i, item in enumerate(contradictions):
                p1     = item["paper1"]
                p2     = item["paper2"]
                analysis = item.get("llm_analysis", "")

                verdict = contradiction_verdict(item)
                verdict_color = "🔴" if verdict == "CONTRADICTION" else ("🟡" if verdict == "AGREEMENT" else "🔵")

                with st.expander(f"{verdict_color} Pair {i+1}: {verdict} — {p1['title'][:40]}... vs {p2['title'][:40]}..."):
                    col1, col2 = st.columns(2)
                    for column, paper, evidence in ((col1, p1, item.get("evidence_1")),
                                                    (col2, p2, item.get("evidence_2"))):
                        with column:
                            st.markdown(f"**{paper['title']}** ({paper['year']})")
                            if evidence:
                                st.info(f"“{evidence['text']}”  \n`{evidence['id']}`")
                    detail = [f"**Verdict:** {verdict}"]
                    if item.get("confidence") is not None:
                        detail.append(f"LLM confidence {item['confidence']:.2f} (uncalibrated)")
                    if item.get("nli_contradiction") is not None:
                        detail.append(f"NLI contradiction score {item['nli_contradiction']:.2f}")
                    if item.get("shared_concept_names"):
                        detail.append("shared concepts: " + ", ".join(item["shared_concept_names"][:6]))
                    st.markdown(" · ".join(detail))
                    try:
                        parsed = json.loads(analysis)
                        st.markdown(f"**Reason:** {parsed.get('reason', '')}")
                        if parsed.get("claim_1") or parsed.get("claim_2"):
                            st.markdown(f"- Paper 1 claims: {parsed.get('claim_1', '')}\n"
                                        f"- Paper 2 claims: {parsed.get('claim_2', '')}")
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        st.markdown("**LLM Analysis:**")
                        st.markdown(analysis)

    # ── HYPOTHESIS MODE ───────────────────────────────
    elif "hypothesis" in mode.lower():
        with st.spinner("Running hypothesis generation pipeline..."):
            result = llm_hypothesis(llm_client, driver, query, top_k=top_k)

        hypotheses = result.get("hypotheses", [])
        st.info(f"Generated {len(hypotheses)} research hypotheses")

        if not hypotheses:
            st.warning("No hypothesis candidates found for this query.")
        else:
            for i, item in enumerate(hypotheses):
                h = item.get("paper", {})
                llm_text = item.get("llm_hypothesis", "")

                with st.expander(f"💡 Hypothesis {i+1}: {h.get('title', '')} ({h.get('year', '')})"):
                    st.markdown(f"**Category:** {h.get('category', 'N/A')}")
                    names = h.get("shared_concept_names") or []
                    st.markdown(f"**Shared Concepts ({h.get('shared_concepts', len(names))}):** "
                                + (", ".join(names[:10]) or "N/A"))
                    if h.get("example_paper_title"):
                        st.markdown(f"**Example paper using the method near a linking concept:** "
                                    f"{h['example_paper_title']} · citation links between the two areas: "
                                    f"{h.get('citation_links', 0)}")
                    if h.get("novel_methods"):
                        st.markdown("**Methods new to this topic's nearest papers:** "
                                    + ", ".join(h["novel_methods"][:8]))
                    st.markdown(f"**Supporting Papers:** {h.get('supporting_papers', 'N/A')}")
                    st.markdown(f"**Evidence Score:** {h.get('evidence_score', 'N/A')}")
                    st.markdown(f"**Feasibility:** {item.get('feasibility', 'UNKNOWN')}")
                    st.markdown("**Generated Hypothesis:**")
                    st.markdown(llm_text)
                    st.markdown(f"**Missing Evidence:** {item.get('missing_evidence', 'Not provided')}")

    # ── RELATED WORK MODE ─────────────────────────────
    elif "related" in mode.lower():
        with st.spinner("Finding related work through semantic, keyword, and co-citation signals..."):
            result = related_work(driver, query, top_k=top_k)
        st.info(f"Suggestions from {result['neighbours']} nearest papers and their citations "
                "(evaluated on citation recommendation: +28% Recall@20 over text-only retrieval; RESULTS §2f)")
        if not result["papers"]:
            st.warning("No related work found.")
        else:
            st.markdown("### 🕸️ Citation map")
            st.caption("Numbers match the list below. Hover a node or edge for details; drag nodes to rearrange, "
                       "scroll to zoom. Grey nodes are the similar papers whose reference lists back the "
                       "co-citation signal.")
            theme = getattr(getattr(st.context, "theme", None), "type", None) or "dark"
            components.html(graph_html(result, theme=theme), height=580, scrolling=False)
            graph = result.get("graph") or {}
            links = sum(1 for e in graph.get("edges", []) if e["kind"] == "cites")
            st.caption(f"{len(graph.get('nodes', []))} similar papers shown · {links} citation(s) among the suggestions")
            st.markdown("### 📄 Suggestions")
        number = {p["id"]: i for i, p in enumerate(result["papers"], 1)}

        def cite_line(item):
            n = number.get(item["id"])
            tag = f"**[{n}]** " if n else ""
            return f"- {tag}{item['title']} ({item.get('year') or 'n.d.'})"

        for i, paper in enumerate(result["papers"], 1):
            with st.expander(f"{i}. {paper['title']} ({paper['year']})"):
                st.markdown(f"**Why:** {paper['why']}")
                st.markdown(paper.get("abstract") or "_No abstract available._")
                similar = paper.get("cited_by_similar", [])
                if similar:
                    st.markdown(f"**Cited by {len(similar)} of the similar papers** (the co-citation evidence):")
                    st.markdown("\n".join(cite_line(x) for x in similar))
                if paper.get("cites"):
                    st.markdown("**Cites these other suggestions:**")
                    st.markdown("\n".join(cite_line(x) for x in paper["cites"]))
                if paper.get("cited_by"):
                    st.markdown("**Cited by these other suggestions:**")
                    st.markdown("\n".join(cite_line(x) for x in paper["cited_by"]))
                st.caption(f"`{paper['id']}`")

        if result["papers"]:
            citing = {}
            for paper in result["papers"]:
                for x in paper.get("cited_by_similar", []):
                    citing.setdefault(x["id"], {**x, "targets": []})["targets"].append(number[paper["id"]])
            inner = [(p, c) for p in result["papers"] for c in p.get("cites", [])]
            st.markdown("### 🔗 All citations used")
            st.caption("Every citation link behind the suggestions, from the stored citation graph "
                       "(Semantic Scholar and OpenAlex references within the corpus).")
            with st.expander(f"Similar papers whose reference lists were used ({len(citing)})", expanded=True):
                rows = sorted(citing.values(), key=lambda x: (-len(x["targets"]), x["title"]))
                st.markdown("\n".join(
                    f"- {x['title']} ({x.get('year') or 'n.d.'}) → cites "
                    + ", ".join(f"[{t}]" for t in sorted(x["targets"])) for x in rows) or "_None._")
            with st.expander(f"Citations among the suggestions ({len(inner)})"):
                st.markdown("\n".join(
                    f"- [{number[p['id']]}] {p['title']} → [{number[c['id']]}] {c['title']}" for p, c in inner)
                    or "_None._")

elif run and not query:
    st.warning("Please enter a query first.")
