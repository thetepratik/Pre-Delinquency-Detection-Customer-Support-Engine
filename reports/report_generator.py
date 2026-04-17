"""
report_generator.py
Auto-generates a rich HTML risk report for any customer assessment.

The HTML report includes:
  - Risk gauge / score summary
  - SHAP factor breakdown table
  - Intervention plan
  - What-If improvement scenarios
  - Audit trail summary
  - Printable / shareable (single self-contained HTML file)

Usage:
    from reports.report_generator import generate_report
    html = generate_report(risk_result, explanation, plan, whatif_report)
    with open("report.html", "w") as f:
        f.write(html)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import datetime


# ──────────────────────────────────────────────────────────────────────────────
# GAUGE SVG
# ──────────────────────────────────────────────────────────────────────────────

def _gauge_svg(score: int, category: str) -> str:
    color = {"High": "#DC2626", "Medium": "#CA8A04", "Low": "#16A34A"}.get(category, "#6B7280")
    # Arc is 180° wide; score 0→100 maps to 0°→180°
    angle_deg = score * 1.8         # 0–180
    # Convert to SVG arc path (approximation via rotation)
    cx, cy, r = 150, 130, 100
    import math
    # Needle tip
    angle_rad = math.radians(180 - angle_deg)   # start from left
    nx = cx + r * math.cos(angle_rad)
    ny = cy - r * math.sin(angle_rad)

    def arc_path(start_pct, end_pct, arc_color, arc_r=90):
        s_deg = start_pct * 1.8
        e_deg = end_pct   * 1.8
        s_rad = math.radians(180 - s_deg)
        e_rad = math.radians(180 - e_deg)
        x1 = cx + arc_r * math.cos(s_rad)
        y1 = cy - arc_r * math.sin(s_rad)
        x2 = cx + arc_r * math.cos(e_rad)
        y2 = cy - arc_r * math.sin(e_rad)
        large = 1 if (e_deg - s_deg) > 180 else 0
        return f'<path d="M {x1:.1f} {y1:.1f} A {arc_r} {arc_r} 0 {large} 1 {x2:.1f} {y2:.1f}" stroke="{arc_color}" stroke-width="16" fill="none" stroke-linecap="round"/>'

    return f"""
    <svg viewBox="0 0 300 160" xmlns="http://www.w3.org/2000/svg" width="300" height="160">
      {arc_path(0,  30,  "#16A34A")}
      {arc_path(30, 60,  "#CA8A04")}
      {arc_path(60, 100, "#DC2626")}
      <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}"
            stroke="{color}" stroke-width="4" stroke-linecap="round"/>
      <circle cx="{cx}" cy="{cy}" r="8" fill="{color}"/>
      <text x="{cx}" y="{cy + 28}" text-anchor="middle" font-size="28"
            font-weight="bold" fill="{color}">{score}</text>
      <text x="{cx}" y="{cy + 48}" text-anchor="middle" font-size="14"
            fill="{color}">{category} Risk</text>
      <text x="18" y="{cy + 20}" font-size="11" fill="#6B7280">0</text>
      <text x="270" y="{cy + 20}" font-size="11" fill="#6B7280">100</text>
    </svg>"""


# ──────────────────────────────────────────────────────────────────────────────
# MAIN GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def generate_report(
    risk_result: dict,
    explanation: dict,
    plan: dict,
    whatif_report: dict | None = None,
    network_result: dict | None = None,
) -> str:
    """
    Generates a self-contained HTML risk report.

    Args:
        risk_result  : output of RiskScorer.score().to_dict()
        explanation  : output of EarlyAssistExplainer.explain().to_dict()
        plan         : output of InterventionEngine.recommend().to_dict()
        whatif_report: (optional) WhatIfReport.to_dict()
        network_result: (optional) NetworkRiskResult dict

    Returns:
        str: Complete HTML document
    """
    score    = risk_result.get("risk_score", 0)
    category = risk_result.get("risk_category", "Unknown")
    cid      = risk_result.get("customer_id", "Unknown")
    prob     = risk_result.get("risk_probability", 0)
    votes    = risk_result.get("model_votes", {})

    color = {"High": "#DC2626", "Medium": "#CA8A04", "Low": "#16A34A"}.get(category, "#6B7280")
    emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(category, "⚪")

    # ── Factor rows ────────────────────────────────────────────────────────────
    factor_rows = ""
    for f in explanation.get("top_factors", []):
        sv = f.get("shap_value", 0)
        direction = "↑ Increases Risk" if sv > 0 else "↓ Reduces Risk"
        dir_color = "#DC2626" if sv > 0 else "#16A34A"
        bar_width  = min(100, int(abs(sv) * 400))
        bar_color  = "#FCA5A5" if sv > 0 else "#86EFAC"
        factor_rows += f"""
        <tr>
          <td><strong>{f.get('label', f.get('feature', ''))}</strong></td>
          <td style="color:{dir_color}">{direction}</td>
          <td><span style="font-weight:bold;color:{dir_color}">{sv:+.4f}</span></td>
          <td>
            <div style="background:#F3F4F6;border-radius:4px;height:12px;width:180px">
              <div style="background:{bar_color};height:12px;width:{bar_width}px;border-radius:4px"></div>
            </div>
          </td>
          <td style="font-size:0.85em;color:#6B7280;max-width:300px">{f.get('narrative','')}</td>
        </tr>"""

    # ── Intervention rows ──────────────────────────────────────────────────────
    primary = plan.get("primary_action", {})
    urg_color = {"critical": "#DC2626", "high": "#F97316", "medium": "#CA8A04", "low": "#16A34A"}.get(
        primary.get("urgency", "low"), "#6B7280"
    )

    secondary_rows = ""
    for sa in plan.get("secondary_actions", []):
        secondary_rows += f"""
        <tr>
          <td><code>{sa.get('action_id','')}</code></td>
          <td>{sa.get('type','')}</td>
          <td>{sa.get('channel','')}</td>
          <td>{sa.get('urgency','').upper()}</td>
          <td style="font-size:0.85em">{sa.get('description','')}</td>
        </tr>"""

    # ── What-If rows ───────────────────────────────────────────────────────────
    whatif_rows = ""
    if whatif_report:
        for sc in whatif_report.get("top_scenarios", [])[:6]:
            reduction = sc.get("score_reduction", 0)
            whatif_rows += f"""
            <tr>
              <td><strong>#{sc.get('rank','')}</strong></td>
              <td>{sc.get('action','')}</td>
              <td>{sc.get('new_score','')}/100</td>
              <td style="color:#16A34A;font-weight:bold">-{reduction} pts</td>
              <td>{sc.get('pct_improvement',0):.0f}%</td>
              <td><span class="badge-{sc.get('feasibility','')}">{sc.get('feasibility','')}</span></td>
              <td>{sc.get('owner','')}</td>
            </tr>"""

    # ── Network section ────────────────────────────────────────────────────────
    network_html = ""
    if network_result:
        amp = network_result.get("amplification", 0)
        net_score = network_result.get("network_score", score)
        alert_color = "#FEE2E2" if network_result.get("community_alert") else "#F0FDF4"
        network_html = f"""
        <div class="card" style="background:{alert_color}">
          <h2>🕸️ Network Risk Analysis</h2>
          <table><tbody>
            <tr><td><strong>Individual Score</strong></td><td>{network_result.get('base_score',score)}/100</td></tr>
            <tr><td><strong>Network-Adjusted Score</strong></td><td style="font-weight:bold;color:{color}">{net_score}/100 (+{amp})</td></tr>
            <tr><td><strong>Cluster Size</strong></td><td>{network_result.get('cluster_size',1)} customers</td></tr>
            <tr><td><strong>Community Avg Risk</strong></td><td>{network_result.get('cluster_avg_risk',0):.1f}/100</td></tr>
            <tr><td><strong>Community Alert</strong></td><td>{'⚠️ YES' if network_result.get('community_alert') else '✅ NO'}</td></tr>
          </tbody></table>
          <p style="margin-top:1rem;font-style:italic">{network_result.get('narrative','')}</p>
        </div>"""

    # ── Governance badge ───────────────────────────────────────────────────────
    tier = plan.get("governance_tier", "auto")
    tier_color = {"auto": "#16A34A", "human_review": "#CA8A04", "critical": "#DC2626"}.get(tier, "#6B7280")
    approval_badge = (
        '<span style="background:#FEE2E2;color:#DC2626;padding:4px 10px;border-radius:20px;font-weight:bold">⚠️ Human Approval Required</span>'
        if plan.get("requires_human_approval")
        else '<span style="background:#DCFCE7;color:#16A34A;padding:4px 10px;border-radius:20px;font-weight:bold">✅ Auto-Approved</span>'
    )

    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EarlyAssist Risk Report — {cid}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #F8FAFC; color: #1E293B; }}
  .header {{ background: linear-gradient(135deg,#0D1F3C 0%,#065A82 100%); color: white;
             padding: 2rem 3rem; display: flex; justify-content: space-between; align-items: center; }}
  .header h1 {{ font-size: 1.8rem; }}
  .header-meta {{ text-align: right; opacity: 0.85; font-size: 0.9rem; }}
  .container {{ max-width: 1100px; margin: 2rem auto; padding: 0 1.5rem; }}
  .card {{ background: white; border-radius: 12px; padding: 1.5rem 2rem; margin-bottom: 1.5rem;
           box-shadow: 0 1px 4px rgba(0,0,0,0.08); border: 1px solid #E2E8F0; }}
  h2 {{ font-size: 1.2rem; color: #0D1F3C; margin-bottom: 1rem; padding-bottom: 0.5rem;
        border-bottom: 2px solid #E2E8F0; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
  .score-badge {{ font-size: 3rem; font-weight: 900; color: {color}; }}
  .badge-immediate {{ background:#DCFCE7; color:#16A34A; padding:2px 8px; border-radius:10px; font-size:0.8rem; }}
  .badge-short_term {{ background:#FEF9C3; color:#CA8A04; padding:2px 8px; border-radius:10px; font-size:0.8rem; }}
  .badge-medium_term {{ background:#FEE2E2; color:#DC2626; padding:2px 8px; border-radius:10px; font-size:0.8rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th {{ background: #F1F5F9; padding: 8px 12px; text-align: left; font-weight: 600; color: #475569; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #F1F5F9; vertical-align: middle; }}
  tr:hover td {{ background: #F8FAFC; }}
  code {{ background: #EFF6FF; color: #1D4ED8; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; }}
  .message-box {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;
                  padding: 1rem; font-style: italic; color: #475569; margin-top: 0.5rem; }}
  .metric-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }}
  .metric {{ background: white; border-radius: 10px; padding: 1rem; text-align: center;
             border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .metric-val {{ font-size: 2rem; font-weight: 800; color: {color}; }}
  .metric-label {{ font-size: 0.8rem; color: #94A3B8; margin-top: 4px; }}
  .footer {{ text-align: center; color: #94A3B8; font-size: 0.85rem; padding: 2rem 0; }}
  @media print {{ body {{ background: white; }} .header {{ -webkit-print-color-adjust: exact; }} }}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>🏦 Barclays EarlyAssist</h1>
    <p style="opacity:0.85;margin-top:4px">Pre-Delinquency Risk Report</p>
  </div>
  <div class="header-meta">
    <strong>Customer:</strong> {cid}<br>
    <strong>Generated:</strong> {now}<br>
    <strong>Classification:</strong> CONFIDENTIAL
  </div>
</div>

<div class="container">

  <!-- Metrics Row -->
  <div class="metric-grid">
    <div class="metric">
      <div class="metric-val">{score}</div>
      <div class="metric-label">Risk Score (0–100)</div>
    </div>
    <div class="metric">
      <div class="metric-val" style="font-size:1.4rem">{emoji} {category}</div>
      <div class="metric-label">Risk Category</div>
    </div>
    <div class="metric">
      <div class="metric-val">{prob:.1%}</div>
      <div class="metric-label">Default Probability</div>
    </div>
    <div class="metric">
      <div class="metric-val" style="font-size:1.2rem">{plan.get('governance_tier','').replace('_',' ').title()}</div>
      <div class="metric-label">Governance Tier</div>
    </div>
  </div>

  <!-- Score + Summary -->
  <div class="grid-2">
    <div class="card">
      <h2>📊 Risk Score</h2>
      {_gauge_svg(score, category)}
      <table style="margin-top:1rem"><tbody>
        <tr><td>XGBoost</td><td><strong>{votes.get('xgboost', 0):.4f}</strong></td></tr>
        <tr><td>LightGBM</td><td><strong>{votes.get('lightgbm', 0):.4f}</strong></td></tr>
        <tr><td>Ensemble</td><td><strong>{prob:.4f}</strong></td></tr>
        <tr><td>Approval</td><td>{approval_badge}</td></tr>
      </tbody></table>
    </div>
    <div class="card">
      <h2>📝 Assessment Summary</h2>
      <p style="line-height:1.7;color:#475569">{explanation.get('summary_text','')}</p>
      <hr style="margin:1rem 0;border-color:#F1F5F9">
      <h3 style="font-size:1rem;margin-bottom:0.5rem">Governance Decision</h3>
      <p style="color:{tier_color};font-weight:600">{tier.replace('_',' ').upper()}</p>
      <p style="font-size:0.85em;color:#94A3B8;margin-top:0.5rem">{plan.get('rationale_summary','')}</p>
    </div>
  </div>

  <!-- SHAP Factors -->
  <div class="card">
    <h2>🔍 Risk Factor Explanation (SHAP)</h2>
    <table>
      <thead><tr>
        <th>Feature</th><th>Direction</th><th>SHAP Value</th><th>Impact Bar</th><th>Narrative</th>
      </tr></thead>
      <tbody>{factor_rows}</tbody>
    </table>
  </div>

  <!-- Intervention -->
  <div class="card">
    <h2>🎯 Recommended Intervention</h2>
    <table style="margin-bottom:1rem"><tbody>
      <tr><td><strong>Action</strong></td>
          <td><code>{primary.get('action_id','')}</code> — {primary.get('description','')}</td></tr>
      <tr><td><strong>Type</strong></td><td>{primary.get('type','')} via {primary.get('channel','')}</td></tr>
      <tr><td><strong>Urgency</strong></td>
          <td style="color:{urg_color};font-weight:bold">{primary.get('urgency','').upper()}</td></tr>
      <tr><td><strong>Auto-Approved</strong></td>
          <td>{'✅ Yes' if primary.get('auto_approved') else '⚠️ No — awaiting human review'}</td></tr>
    </tbody></table>
    <div class="message-box">📨 {primary.get('message_preview','')}</div>
    {f'<br><h3 style="font-size:1rem;margin-bottom:0.5rem">Secondary Actions</h3><table><thead><tr><th>Action</th><th>Type</th><th>Channel</th><th>Urgency</th><th>Description</th></tr></thead><tbody>{secondary_rows}</tbody></table>' if secondary_rows else ''}
  </div>

  <!-- What-If -->
  {f'''<div class="card">
    <h2>💡 What-If Improvement Scenarios</h2>
    <p style="color:#475569;margin-bottom:1rem">{whatif_report.get("recommendation_summary","")}</p>
    <table>
      <thead><tr><th>Rank</th><th>Action</th><th>New Score</th>
      <th>Reduction</th><th>Improvement</th><th>Feasibility</th><th>Owner</th></tr></thead>
      <tbody>{whatif_rows}</tbody>
    </table>
    <p style="color:#94A3B8;font-size:0.8em;margin-top:0.5rem">
      Estimated score combining top-3 actions: <strong>{whatif_report.get("combined_estimate",score)}/100</strong>
    </p>
  </div>''' if whatif_report and whatif_rows else ''}

  <!-- Network -->
  {network_html}

  <div class="footer">
    Generated by Barclays EarlyAssist v1.0 &nbsp;|&nbsp; Team SarvaConquerors &nbsp;|&nbsp; ZerveHack 2026
    <br>This report is auto-generated by AI and must be reviewed by a qualified analyst before action is taken.
  </div>

</div>
</body>
</html>"""

    return html


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from models.risk_scorer import RiskScorer
    from explainability.explainer import EarlyAssistExplainer
    from intervention.intervention_engine import InterventionEngine
    from analysis.whatif_engine import WhatIfEngine

    customer = {
        "customer_id": "REPORT_DEMO", "age": 34, "employment_type": "Self-Employed",
        "monthly_income": 30_000, "income_last_month": 15_000, "income_drop_ratio": 0.5,
        "credit_score": 540, "active_loans": 3, "total_outstanding_debt": 700_000,
        "monthly_emi": 18_000, "debt_to_income": 1.94, "savings_balance": 8_000,
        "savings_depletion_rate": 0.5, "avg_monthly_spend": 28_000, "spending_spike_ratio": 1.4,
        "late_payment_count": 3, "days_past_due": 15, "payment_cycling": 1,
        "new_loan_inquiries": 2, "loan_stacking": 1, "emi_to_income_ratio": 1.2,
        "debt_acceleration_velocity": 0.25, "funding_source_dependency": 1.4,
    }

    scorer    = RiskScorer().load()
    explainer = EarlyAssistExplainer().load()
    engine    = InterventionEngine()
    wi_engine = WhatIfEngine()

    risk    = scorer.score(customer)
    exp     = explainer.explain(customer, risk.risk_score, risk.risk_category)
    factors = [f.__dict__ for f in exp.top_factors]
    plan    = engine.recommend(customer, risk.risk_score, risk.risk_category, factors)
    whatif  = wi_engine.analyse(customer, risk.risk_score, risk.risk_category)

    html = generate_report(
        risk.to_dict(), exp.to_dict(), plan.to_dict(), whatif.to_dict()
    )

    out = "reports/risk_report_demo.html"
    os.makedirs("reports", exist_ok=True)
    with open(out, "w") as f:
        f.write(html)
    print(f"✅  Report saved to {out}")
