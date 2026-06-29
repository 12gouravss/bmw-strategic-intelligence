import sys
sys.path.append(".")

import json
import gradio as gr
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("./data")


def load_results():
    with open(DATA_DIR / "analysis_results.json") as f:
        return json.load(f)

def load_stats():
    articles = json.load(open(DATA_DIR / "articles.json"))
    chunks = json.load(open(DATA_DIR / "chunks.json"))
    sources = {}
    for a in articles:
        s = a.get("source", "unknown")
        sources[s] = sources.get(s, 0) + 1
    return {"total_articles": len(articles), "total_chunks": len(chunks), "sources": sources}

RESULTS = load_results()
STATS = load_stats()


def render_sources_md(section_key):
    sources = RESULTS.get(section_key, {}).get("sources", [])
    if not sources:
        return ""
    md = "#### Sources\n"
    for s in sources:
        url = s.get("url", "")
        title = s.get("title", "Untitled")
        source = s.get("source", "")
        if url:
            md += f"- [{source}: {title}]({url})\n"
        else:
            md += f"- {source}: {title}\n"
    return md


def level_color(level):
    return {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}.get(level, "#7f8c8d")

def priority_badge(priority):
    color = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}.get(priority, "#7f8c8d")
    return f'<span style="background:{color};color:white;padding:4px 12px;border-radius:12px;font-size:12px;font-weight:700;">{priority} PRIORITY</span>'


CUSTOM_CSS = """
.gradio-container { max-width: 1280px !important; margin: auto !important; font-family: 'Inter', -apple-system, sans-serif; }
#hero { background: linear-gradient(120deg, #0b1f3a 0%, #1565c0 100%); padding: 32px; border-radius: 14px; margin-bottom: 8px; color: white; }
#hero h1 { margin: 0; font-size: 30px; font-weight: 800; }
#hero p { margin: 6px 0 0 0; opacity: 0.9; }
.metric-grid { display: flex; gap: 14px; flex-wrap: wrap; margin: 16px 0; }
.metric-card { flex: 1; min-width: 150px; background: #16213e; border: 1px solid #2c3e6e; border-radius: 12px; padding: 18px; text-align: center; }
.metric-card .num { font-size: 30px; font-weight: 800; color: #4da3ff; }
.metric-card .lbl { font-size: 13px; color: #9fb3d9; margin-top: 4px; }
.intel-card { background: #16213e; border-radius: 10px; padding: 18px; margin: 12px 0; }
"""


def source_chart():
    s = STATS["sources"]
    fig = px.pie(names=list(s.keys()), values=list(s.values()), hole=0.45,
                 color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_layout(title="Data Sources", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#e0e0e0"), height=340)
    return fig

def sentiment_gauge():
    score = RESULTS["sentiment"]["overall_score"] * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title={"text": f"Sentiment: {RESULTS['sentiment']['label']}"},
        number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4da3ff"},
               "steps": [{"range": [0, 40], "color": "#e74c3c"},
                         {"range": [40, 60], "color": "#f39c12"},
                         {"range": [60, 100], "color": "#27ae60"}]}))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e0e0e0"), height=300)
    return fig

def sentiment_distribution():
    s = RESULTS["sentiment"]
    fig = go.Figure(data=[go.Bar(x=["Positive", "Neutral", "Negative"],
        y=[s["positive_count"], s["neutral_count"], s["negative_count"]],
        marker_color=["#27ae60", "#95a5a6", "#e74c3c"])])
    fig.update_layout(title="Article Sentiment Distribution", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e0e0e0"), height=300)
    return fig

def sentiment_comparison_chart():
    comp = RESULTS.get("sentiment_comparison", {})
    fig = go.Figure(data=[go.Bar(
        x=["BMW Official", "Independent News"],
        y=[comp.get("official_avg", 0), comp.get("independent_avg", 0)],
        marker_color=["#1565c0", "#f39c12"],
        text=[comp.get("official_avg", 0), comp.get("independent_avg", 0)],
        textposition="auto"
    )])
    fig.update_layout(
        title="Sentiment: BMW Official vs Independent News",
        yaxis=dict(title="Sentiment Score (-1 to +1)", range=[-1, 1]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"), height=320
    )
    return fig

def quadrant_chart():
    level_to_num = {"High": 3, "Medium": 2, "Low": 1}
    fig = go.Figure()

    opp_x, opp_y, opp_text = [], [], []
    for o in RESULTS["opportunities"]["items"]:
        opp_x.append(o.get("confidence", 50) - 3)
        opp_y.append(level_to_num.get(o.get("impact_level", "Medium"), 2) + 0.15)
        opp_text.append(o.get("title", ""))
    fig.add_trace(go.Scatter(
        x=opp_x, y=opp_y, mode="markers",
        name="Opportunities", text=opp_text,
        hovertemplate="<b>%{text}</b><br>Confidence: %{x}%<br>Impact: %{y}<extra></extra>",
        marker=dict(size=22, color="#27ae60", line=dict(width=2, color="white"))
    ))

    risk_x, risk_y, risk_text = [], [], []
    for r in RESULTS["risks"]["items"]:
        risk_x.append(r.get("confidence", 50))
        risk_y.append(level_to_num.get(r.get("severity", "Medium"), 2))
        risk_text.append(r.get("title", ""))
    fig.add_trace(go.Scatter(
        x=risk_x, y=risk_y, mode="markers",
        name="Risks", text=risk_text,
        hovertemplate="<b>%{text}</b><br>Confidence: %{x}%<br>Severity: %{y}<extra></extra>",
        marker=dict(size=22, color="#e74c3c", line=dict(width=2, color="white"))
    ))

    fig.add_hline(y=2, line_dash="dash", line_color="#555")
    fig.add_vline(x=70, line_dash="dash", line_color="#555")
    fig.add_annotation(x=88, y=3.4, text="ACT NOW", showarrow=False,
                       font=dict(color="#4da3ff", size=13))
    fig.add_annotation(x=30, y=3.4, text="MONITOR", showarrow=False,
                       font=dict(color="#888", size=12))
    fig.update_layout(
        title="Strategic Priority Matrix — Impact vs Confidence",
        xaxis=dict(title="Confidence (%)", range=[0, 105]),
        yaxis=dict(title="Impact / Severity", tickvals=[1, 2, 3],
                   ticktext=["Low", "Medium", "High"], range=[0.5, 3.7]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"), height=450, showlegend=True
    )
    return fig


def render_metrics():
    return f"""
<div class="metric-grid">
  <div class="metric-card"><div class="num">{STATS['total_articles']}</div><div class="lbl">Documents Collected</div></div>
  <div class="metric-card"><div class="num">{STATS['total_chunks']}</div><div class="lbl">Knowledge Chunks</div></div>
  <div class="metric-card"><div class="num">{len(STATS['sources'])}</div><div class="lbl">Data Sources</div></div>
  <div class="metric-card"><div class="num">14B</div><div class="lbl">Qwen 2.5 (Local)</div></div>
</div>
<div class="intel-card">
<b style="color:#fff;">Technology Stack</b><br>
<span style="color:#9fb3d9;font-size:14px;">
LLM: Qwen 2.5 14B (open-source, local) &nbsp;|&nbsp; Embeddings: BAAI/bge-m3 (1024-dim) &nbsp;|&nbsp; Reranker: bge-reranker-v2-m3<br>
Vector DB: LanceDB &nbsp;|&nbsp; Retrieval: Hybrid Search (BM25 + Vector + RRF + Reranker) &nbsp;|&nbsp; UI: Gradio
</span>
</div>
"""

def render_opportunities():
    html = ""
    for o in RESULTS["opportunities"]["items"]:
        c, conf = level_color(o.get("impact_level", "Medium")), o.get("confidence", 0)
        html += f"""<div class="intel-card" style="border-left:5px solid {c};">
<h3 style="margin:0;color:#fff;">🟢 {o.get('title','')}</h3>
<p style="color:#cfd8e8;">{o.get('description','')}</p>
<p style="color:#8fd9a8;font-size:13px;"><b>Evidence:</b> {o.get('evidence','')}</p>
<div style="display:flex;gap:16px;align-items:center;">
<span style="color:{c};font-weight:700;">Impact: {o.get('impact_level','')}</span>
<span style="color:#9fb3d9;">Confidence:</span>
<div style="flex:1;max-width:200px;background:#0d1830;border-radius:10px;height:14px;">
<div style="width:{conf}%;background:{c};height:14px;border-radius:10px;"></div></div>
<span style="color:#fff;">{conf}%</span></div></div>"""
    return html

def render_risks():
    html = ""
    for r in RESULTS["risks"]["items"]:
        c, conf = level_color(r.get("severity", "Medium")), r.get("confidence", 0)
        html += f"""<div class="intel-card" style="border-left:5px solid {c};">
<h3 style="margin:0;color:#fff;">🔴 {r.get('title','')}</h3>
<p style="color:#cfd8e8;"><b>Category:</b> {r.get('category','')}</p>
<p style="color:#f0a0a0;font-size:13px;"><b>Evidence:</b> {r.get('evidence','')}</p>
<div style="display:flex;gap:16px;align-items:center;">
<span style="color:{c};font-weight:700;">Severity: {r.get('severity','')}</span>
<span style="color:#9fb3d9;">Confidence:</span>
<div style="flex:1;max-width:200px;background:#0d1830;border-radius:10px;height:14px;">
<div style="width:{conf}%;background:{c};height:14px;border-radius:10px;"></div></div>
<span style="color:#fff;">{conf}%</span></div></div>"""
    return html

def render_trends():
    html = ""
    for t in RESULTS["trends"]["items"]:
        c = level_color(t.get("relevance", "Medium"))
        html += f"""<div class="intel-card" style="border-left:5px solid {c};">
<h3 style="margin:0;color:#fff;">📈 {t.get('title','')}</h3>
<p style="color:#cfd8e8;">{t.get('description','')}</p>
<p style="color:#a8c8f0;font-size:13px;"><b>Evidence:</b> {t.get('evidence','')}</p>
<span style="color:{c};font-weight:700;">Relevance: {t.get('relevance','')}</span></div>"""
    return html

def render_recommendations():
    html = ""
    for i, rec in enumerate(RESULTS["recommendations"]["items"], 1):
        imp, rk = rec.get("expected_impact", {}), rec.get("risk_assessment", {})
        ev = "".join(f"<li style='color:#8fd9a8;'>{e}</li>" for e in rec.get("supporting_evidence", []))
        html += f"""<div class="intel-card" style="border:1px solid #2c3e6e;">
<div style="display:flex;justify-content:space-between;align-items:center;">
<h3 style="margin:0;color:#fff;">Recommendation {i}</h3>{priority_badge(rec.get('priority','Medium'))}</div>
<p style="color:#fff;font-size:16px;font-weight:600;">{rec.get('recommendation','')}</p>
<p style="color:#9fb3d9;margin-bottom:2px;"><b>Supporting Evidence:</b></p><ul>{ev}</ul>
<p style="color:#9fb3d9;margin-bottom:2px;"><b>Expected Impact:</b></p>
<ul style="color:#cfd8e8;font-size:13px;"><li><b>Revenue:</b> {imp.get('revenue','')}</li>
<li><b>Market:</b> {imp.get('market','')}</li><li><b>Customer:</b> {imp.get('customer','')}</li></ul>
<p style="color:#9fb3d9;margin-bottom:2px;"><b>Risk Assessment:</b></p>
<ul style="color:#f0a0a0;font-size:13px;"><li><b>Financial:</b> {rk.get('financial','')}</li>
<li><b>Operational:</b> {rk.get('operational','')}</li><li><b>Strategic:</b> {rk.get('strategic','')}</li></ul></div>"""
    return html


def live_query(question):
    if not question.strip():
        return "Please enter a strategic question."
    from src.analyze import custom_query
    res = custom_query(question)
    src = "\n".join(f"- [{s['source']}] {s['title']}" for s in res["sources"])
    return f"{res['answer']}\n\n---\n**Sources:**\n{src}"


def confidence_statement(overall_confidence, num_rounds, research_confidence):
    if overall_confidence >= 80:
        level = "**High confidence.** The recommendations are well-supported by the gathered evidence."
    elif overall_confidence >= 65:
        level = "**Moderate confidence.** The recommendations are reasonably grounded, with some areas that would benefit from more evidence."
    elif overall_confidence >= 50:
        level = "**Limited confidence.** The evidence supports the general direction but specific details carry uncertainty."
    else:
        level = "**Low confidence.** The available evidence was thin; treat these as directional guidance."

    note = ""
    if research_confidence < 70:
        note = (f" Research reached {research_confidence}/100 confidence after {num_rounds} round(s) — "
                f"gaps remain but the agent has proceeded with what was gathered.")
    return f"{level}{note}"


def run_agent_display(goal):
    if not goal.strip():
        return "Please enter a strategic goal.", "", ""

    from src.agent_core import run_reflexive_agent
    trace = run_reflexive_agent(goal, verbose=False)

    reasoning_md = "## Agent Reasoning Process\n\n"
    reasoning_md += f"**Goal:** {trace['goal']}\n\n"
    reasoning_md += f"**Plan:** {trace['plan']['plan']}\n\n"
    reasoning_md += "---\n\n"
    reasoning_md += "### Research Rounds\n\n"

    for r in trace["rounds"]:
        reasoning_md += f"**Round {r['round']}** — Confidence: `{r['confidence']}/100` "
        reasoning_md += f"({'Sufficient' if r['sufficient'] else 'Gaps found'})\n\n"
        for s in r["searches"]:
            reasoning_md += f"- Searched: *\"{s['query']}\"* ({s['num_results']} results)\n"
        if not r["sufficient"] and r["gaps"] != "none":
            reasoning_md += f"- Gap: *{r['gaps']}*\n"
        reasoning_md += "\n"

    research_conf = trace["rounds"][-1]["confidence"] if trace["rounds"] else 0

    recs_md = "## Validated Recommendations\n\n"
    recs_md += f"**Overall Confidence: `{trace['overall_confidence']}/100`**\n\n"
    recs_md += confidence_statement(
        trace["overall_confidence"], len(trace["rounds"]), research_conf
    ) + "\n\n"
    recs_md += "*Each recommendation is validated against evidence and challenged by a contrarian critic.*\n\n---\n\n"

    verdict_emoji = {
        "SUPPORTED": "🟢", "PARTIALLY_SUPPORTED": "🟡", "UNSUPPORTED": "🔴", "UNKNOWN": "⚪"
    }
    robust_emoji = {"STRONG": "💪", "MODERATE": "👍", "WEAK": "⚠️"}

    for i, rec in enumerate(trace["final_recommendations"], 1):
        v_emoji = verdict_emoji.get(rec.get("verdict", "UNKNOWN"), "⚪")
        r_emoji = robust_emoji.get(rec.get("robustness", "MODERATE"), "👍")

        recs_md += f"### {i}. {rec.get('action', 'Recommendation')}\n\n"
        recs_md += f"**Rationale:** {rec.get('rationale', '')}\n\n"
        recs_md += f"{v_emoji} **Validation:** {rec.get('verdict', 'UNKNOWN')} (`{rec.get('confidence', 0)}/100`)\n\n"
        recs_md += f"*{rec.get('validation_reasoning', '')}*\n\n"
        recs_md += f"{r_emoji} **Robustness:** {rec.get('robustness', 'MODERATE')}\n\n"
        recs_md += f"> **Counter-argument:** {rec.get('counterargument', 'N/A')}\n\n"
        recs_md += f"> **Key Risk:** {rec.get('key_risk', 'N/A')}\n\n"
        if rec.get("blind_spot"):
            recs_md += f"> **Blind Spot:** {rec.get('blind_spot', '')}\n\n"
        recs_md += "---\n\n"

    status_md = (f"✅ Completed: {len(trace['rounds'])} research round(s), "
                 f"{len(trace['final_recommendations'])} recommendation(s), "
                 f"overall confidence {trace['overall_confidence']}/100.")

    return status_md, reasoning_md, recs_md


def sentiment_gap_text():
    comp = RESULTS.get("sentiment_comparison", {})
    return f"**Gap: {comp.get('gap', 0)}** — {comp.get('interpretation', '')}"


def refresh_everything(progress=gr.Progress()):
    try:
        from src.collect import collect_all
        from src.process import process_all
        from src.analyze import (analyze_opportunities, analyze_risks, analyze_trends,
                                  analyze_competitors, generate_recommendations, generate_ceo_briefing)
        from src.sentiment import compute_sentiment, sentiment_summary, compare_official_vs_independent

        progress(0.1, desc="Collecting from live sources...")
        collect_all()
        progress(0.25, desc="Processing and indexing...")
        process_all()
        progress(0.4, desc="Analyzing opportunities...")
        results = {}
        results["opportunities"] = analyze_opportunities()
        progress(0.5, desc="Analyzing risks...")
        results["risks"] = analyze_risks()
        progress(0.6, desc="Analyzing trends...")
        results["trends"] = analyze_trends()
        progress(0.7, desc="Analyzing competitors...")
        results["competitors"] = analyze_competitors()
        progress(0.78, desc="Generating recommendations...")
        results["recommendations"] = generate_recommendations()
        progress(0.85, desc="Generating CEO briefing...")
        results["ceo_briefing"] = generate_ceo_briefing()
        progress(0.9, desc="Computing sentiment...")
        results["sentiment"] = compute_sentiment()
        results["sentiment_summary"] = sentiment_summary()
        results["sentiment_comparison"] = compare_official_vs_independent()
        results["generated_at"] = datetime.now().isoformat()

        with open(DATA_DIR / "analysis_results.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        global RESULTS, STATS
        RESULTS = results
        STATS = load_stats()
        progress(1.0, desc="Done")
        msg = f"✅ Full refresh complete at {RESULTS['generated_at'][:16].replace('T', ' ')}."
    except Exception as e:
        msg = f"❌ Refresh error: {str(e)}"

    return (
        msg,
        render_metrics(), source_chart(), quadrant_chart(),
        RESULTS["competitors"]["answer"], render_sources_md("competitors"),
        render_trends(), render_sources_md("trends"),
        render_opportunities(), render_sources_md("opportunities"),
        render_risks(), render_sources_md("risks"),
        sentiment_gauge(), sentiment_distribution(), RESULTS.get("sentiment_summary", ""),
        sentiment_comparison_chart(), sentiment_gap_text(),
        render_recommendations(), render_sources_md("recommendations"),
        RESULTS["ceo_briefing"]["answer"], render_sources_md("ceo_briefing"),
    )


def quick_refresh(progress=gr.Progress()):
    try:
        from src.analyze import (analyze_opportunities, analyze_risks, analyze_trends,
                                  analyze_competitors, generate_recommendations, generate_ceo_briefing)
        from src.sentiment import compute_sentiment, sentiment_summary, compare_official_vs_independent

        progress(0.2, desc="Re-analyzing opportunities and risks...")
        opportunities = analyze_opportunities()
        risks = analyze_risks()
        trends = analyze_trends()
        progress(0.5, desc="Re-analyzing competitors and recommendations...")
        competitors = analyze_competitors()
        recommendations = generate_recommendations()
        progress(0.7, desc="Regenerating CEO briefing...")
        ceo_briefing = generate_ceo_briefing(
            opportunities=opportunities, risks=risks, recommendations=recommendations
        )
        progress(0.85, desc="Computing sentiment...")
        results = {
            "opportunities": opportunities, "risks": risks, "trends": trends,
            "competitors": competitors, "recommendations": recommendations,
            "ceo_briefing": ceo_briefing,
            "sentiment": compute_sentiment(),
            "sentiment_summary": sentiment_summary(),
            "sentiment_comparison": compare_official_vs_independent(),
            "generated_at": datetime.now().isoformat()
        }

        with open(DATA_DIR / "analysis_results.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        global RESULTS, STATS
        RESULTS = results
        STATS = load_stats()
        progress(1.0, desc="Done")

        return (
            "✅ Quick refresh complete.",
            render_metrics(), source_chart(), quadrant_chart(),
            RESULTS["competitors"]["answer"], render_sources_md("competitors"),
            render_trends(), render_sources_md("trends"),
            render_opportunities(), render_sources_md("opportunities"),
            render_risks(), render_sources_md("risks"),
            sentiment_gauge(), sentiment_distribution(), RESULTS.get("sentiment_summary", ""),
            sentiment_comparison_chart(), sentiment_gap_text(),
            render_recommendations(), render_sources_md("recommendations"),
            RESULTS["ceo_briefing"]["answer"], render_sources_md("ceo_briefing"),
        )
    except Exception as e:
        return (f"❌ Quick refresh error: {str(e)}",
                render_metrics(), source_chart(), quadrant_chart(),
                RESULTS["competitors"]["answer"], render_sources_md("competitors"),
                render_trends(), render_sources_md("trends"),
                render_opportunities(), render_sources_md("opportunities"),
                render_risks(), render_sources_md("risks"),
                sentiment_gauge(), sentiment_distribution(), RESULTS.get("sentiment_summary", ""),
                sentiment_comparison_chart(), sentiment_gap_text(),
                render_recommendations(), render_sources_md("recommendations"),
                RESULTS["ceo_briefing"]["answer"], render_sources_md("ceo_briefing"))


def build_dashboard():
    with gr.Blocks(title="BMW Strategic Intelligence", theme=gr.themes.Base(primary_hue="blue"), css=CUSTOM_CSS) as app:

        gr.HTML("""
<div id="hero">
  <div style="display:flex;align-items:center;gap:16px;">
    <img src="https://upload.wikimedia.org/wikipedia/commons/4/44/BMW.svg"
         alt="BMW" style="height:60px;width:60px;background:white;border-radius:50%;padding:4px;">
    <div>
      <h1 style="margin:0;">BMW Strategic Intelligence Dashboard</h1>
      <p style="margin:4px 0 0 0;"><b>AI-Powered Executive Decision Support</b> — BMW Strategic Intelligence Agent</p>
    </div>
  </div>
  <p style="font-size:13px;margin-top:10px;">Qwen 2.5 14B · Hybrid Search (BM25 + Vector + Reranker) · Multi-Source Intelligence</p>
</div>
""")

        with gr.Row():
            quick_refresh_btn = gr.Button("⚡ Quick Refresh — Re-analyze", variant="primary")
            full_refresh_btn = gr.Button("🔄 Full Refresh — Collect + Re-analyze", variant="secondary")
        refresh_msg = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("📊 Overview"):
                ov_metrics = gr.HTML(render_metrics())
                ov_chart = gr.Plot(source_chart())
                gr.Markdown("### Strategic Priority Matrix")
                gr.Markdown("*Impact vs confidence for each opportunity and risk.*")
                ov_quadrant = gr.Plot(quadrant_chart())

            with gr.Tab("🌍 Market Intelligence"):
                gr.Markdown("### Competitive Position")
                mi_competitors = gr.Markdown(RESULTS["competitors"]["answer"])
                mi_comp_sources = gr.Markdown(render_sources_md("competitors"))
                gr.Markdown("### Market Trends")
                mi_trends = gr.HTML(render_trends())
                mi_trends_sources = gr.Markdown(render_sources_md("trends"))

            with gr.Tab("🟢 Opportunities"):
                gr.Markdown("### Opportunity Monitor")
                opp_html = gr.HTML(render_opportunities())
                opp_sources = gr.Markdown(render_sources_md("opportunities"))

            with gr.Tab("🔴 Risks"):
                gr.Markdown("### Risk Monitor")
                risk_html = gr.HTML(render_risks())
                risk_sources = gr.Markdown(render_sources_md("risks"))

            with gr.Tab("💬 Sentiment"):
                gr.Markdown("### Sentiment Analysis")
                with gr.Row():
                    sent_gauge = gr.Plot(sentiment_gauge())
                    sent_dist = gr.Plot(sentiment_distribution())
                sent_summary = gr.Markdown(RESULTS.get("sentiment_summary", ""))
                gr.Markdown("### Official vs Independent — Narrative Gap")
                sent_comp_chart = gr.Plot(sentiment_comparison_chart())
                sent_gap = gr.Markdown(sentiment_gap_text())

            with gr.Tab("🎯 Recommendations"):
                gr.Markdown("### Strategic Recommendations")
                rec_html = gr.HTML(render_recommendations())
                rec_sources = gr.Markdown(render_sources_md("recommendations"))

            with gr.Tab("👔 CEO Briefing"):
                gr.Markdown("### Executive CEO Briefing")
                ceo_text = gr.Markdown(RESULTS["ceo_briefing"]["answer"])
                ceo_sources = gr.Markdown(render_sources_md("ceo_briefing"))

            with gr.Tab("🔎 Ask Intelligence"):
                gr.Markdown("### Ask the Intelligence System")
                q = gr.Textbox(label="Your Strategic Question", lines=2,
                               placeholder="e.g. What is BMW's current EV strategy?")
                btn = gr.Button("Ask", variant="primary")
                out = gr.Markdown()
                btn.click(live_query, inputs=q, outputs=out)

            with gr.Tab("🤖 Reflexive Agent"):
                gr.Markdown("## Autonomous Strategic Agent")
                gr.Markdown(
                    "Give the agent a strategic goal. It will plan its own research, "
                    "run its own searches, assess its confidence and re-plan if needed, "
                    "then recommend actions — validating each against evidence and "
                    "challenging each with a contrarian critic before presenting."
                )
                agent_goal = gr.Textbox(
                    label="Strategic Goal",
                    lines=2,
                    placeholder="e.g. What should BMW do about the China market decline?"
                )
                agent_run_btn = gr.Button("🚀 Run Agent", variant="primary")
                agent_status = gr.Markdown()
                with gr.Row():
                    with gr.Column():
                        agent_reasoning = gr.Markdown()
                    with gr.Column():
                        agent_recs = gr.Markdown()
                agent_run_btn.click(
                    run_agent_display,
                    inputs=agent_goal,
                    outputs=[agent_status, agent_reasoning, agent_recs]
                )

        quick_refresh_btn.click(
            quick_refresh,
            inputs=None,
            outputs=[
                refresh_msg,
                ov_metrics, ov_chart, ov_quadrant,
                mi_competitors, mi_comp_sources,
                mi_trends, mi_trends_sources,
                opp_html, opp_sources,
                risk_html, risk_sources,
                sent_gauge, sent_dist, sent_summary, sent_comp_chart, sent_gap,
                rec_html, rec_sources,
                ceo_text, ceo_sources,
            ]
        )

        full_refresh_btn.click(
            refresh_everything,
            inputs=None,
            outputs=[
                refresh_msg,
                ov_metrics, ov_chart, ov_quadrant,
                mi_competitors, mi_comp_sources,
                mi_trends, mi_trends_sources,
                opp_html, opp_sources,
                risk_html, risk_sources,
                sent_gauge, sent_dist, sent_summary, sent_comp_chart, sent_gap,
                rec_html, rec_sources,
                ceo_text, ceo_sources,
            ]
        )

        gr.HTML('<p style="text-align:center;color:#6b7c9e;margin-top:20px;">BMW Strategic Intelligence Agent — NLP Final Project</p>')

    return app


if __name__ == "__main__":
    app = build_dashboard()
    app.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
