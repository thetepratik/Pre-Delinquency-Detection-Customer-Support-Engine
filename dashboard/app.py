"""
app.py  —  EarlyAssist Streamlit Dashboard (Enhanced v2)
Run: streamlit run dashboard/app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st, pandas as pd, numpy as np
import plotly.graph_objects as go, plotly.express as px, time

st.set_page_config(page_title="Barclays EarlyAssist", page_icon="🏦", layout="wide")
st.markdown("""<style>
.main-header{background:linear-gradient(135deg,#0D1F3C,#065A82);color:white;padding:1.5rem 2rem;border-radius:12px;margin-bottom:1.5rem}
.risk-high{background:#FEE2E2;border-left:5px solid #DC2626;border-radius:8px;padding:1rem}
.risk-medium{background:#FEF9C3;border-left:5px solid #CA8A04;border-radius:8px;padding:1rem}
.risk-low{background:#DCFCE7;border-left:5px solid #16A34A;border-radius:8px;padding:1rem}
.card{background:white;border:1px solid #E2E8F0;border-radius:10px;padding:1.2rem}
.action-card{background:#EFF6FF;border:1px solid #BFDBFE;border-radius:10px;padding:1rem}
.human-gate{background:#FFF7ED;border:2px solid #F97316;border-radius:10px;padding:1rem}
.approved{background:#F0FDF4;border:2px solid #22C55E;border-radius:10px;padding:1rem}
.scenario-card{background:#F0F9FF;border:1px solid #BAE6FD;border-radius:8px;padding:0.8rem;margin:4px 0}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading AI models …")
def load_all():
    from models.risk_scorer import RiskScorer
    from explainability.explainer import EarlyAssistExplainer
    from intervention.intervention_engine import InterventionEngine
    from monitoring.monitor import AuditLogger
    from analysis.whatif_engine import WhatIfEngine
    from analysis.stream_simulator import StreamSimulator
    from utils.graph_network import NetworkRiskEngine
    from analysis.drift_detector import DriftDetector
    return dict(scorer=RiskScorer().load(), explainer=EarlyAssistExplainer().load(),
                engine=InterventionEngine(), logger=AuditLogger(), whatif=WhatIfEngine(),
                stream=StreamSimulator(), network=NetworkRiskEngine(), drift=DriftDetector())

try:
    M = load_all(); models_ok = True
except Exception as e:
    models_ok = False; model_err = str(e)

C_HIGH="#DC2626"; C_MEDIUM="#CA8A04"; C_LOW="#16A34A"
def rcolor(cat): return {"High":C_HIGH,"Medium":C_MEDIUM,"Low":C_LOW}.get(cat,"#6B7280")
def remoji(cat): return {"High":"🔴","Medium":"🟡","Low":"🟢"}.get(cat,"⚪")

def gauge(score, cat):
    clr = rcolor(cat)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score,
        title={"text":f"<b>Risk Score</b><br><span style='color:{clr}'>{cat} Risk</span>"},
        gauge={"axis":{"range":[0,100]},"bar":{"color":clr,"thickness":0.3},
               "steps":[{"range":[0,30],"color":"#DCFCE7"},{"range":[30,60],"color":"#FEF9C3"},{"range":[60,100],"color":"#FEE2E2"}],
               "threshold":{"line":{"color":clr,"width":4},"thickness":0.75,"value":score}},
        number={"font":{"size":44,"color":clr}}))
    fig.update_layout(height=260, margin=dict(l=20,r=20,t=40,b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def shap_chart(factors):
    labels=[f["label"][:32] for f in factors]; values=[f["shap_value"] for f in factors]
    colors=["#EF4444" if v>0 else "#22C55E" for v in values]
    fig=go.Figure(go.Bar(x=values,y=labels,orientation="h",marker_color=colors,
                         text=[f"{'+' if v>0 else ''}{v:.3f}" for v in values],textposition="outside"))
    fig.update_layout(title="<b>SHAP Factor Contributions</b>",xaxis_title="Impact",
                      height=320,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(zeroline=True,zerolinecolor="#9CA3AF",zerolinewidth=2))
    return fig

DEMOS = {
    "DEMO_HIGH":{"customer_id":"DEMO_HIGH","age":29,"employment_type":"Self-Employed",
        "monthly_income":25000,"income_last_month":12000,"income_drop_ratio":0.52,
        "credit_score":520,"active_loans":4,"total_outstanding_debt":800000,
        "monthly_emi":22000,"debt_to_income":2.67,"savings_balance":5000,
        "savings_depletion_rate":0.65,"avg_monthly_spend":30000,"spending_spike_ratio":1.55,
        "late_payment_count":4,"days_past_due":28,"payment_cycling":1,"new_loan_inquiries":3,
        "loan_stacking":1,"emi_to_income_ratio":1.83,"debt_acceleration_velocity":0.35,"funding_source_dependency":1.8},
    "DEMO_MED":{"customer_id":"DEMO_MED","age":38,"employment_type":"Contract",
        "monthly_income":50000,"income_last_month":38000,"income_drop_ratio":0.24,
        "credit_score":630,"active_loans":2,"total_outstanding_debt":400000,
        "monthly_emi":12000,"debt_to_income":0.67,"savings_balance":40000,
        "savings_depletion_rate":0.18,"avg_monthly_spend":35000,"spending_spike_ratio":1.2,
        "late_payment_count":1,"days_past_due":5,"payment_cycling":0,"new_loan_inquiries":1,
        "loan_stacking":0,"emi_to_income_ratio":0.32,"debt_acceleration_velocity":0.08,"funding_source_dependency":0.2},
    "DEMO_LOW":{"customer_id":"DEMO_LOW","age":42,"employment_type":"Salaried",
        "monthly_income":90000,"income_last_month":90000,"income_drop_ratio":0.0,
        "credit_score":760,"active_loans":1,"total_outstanding_debt":250000,
        "monthly_emi":6000,"debt_to_income":0.23,"savings_balance":500000,
        "savings_depletion_rate":0.01,"avg_monthly_spend":45000,"spending_spike_ratio":0.95,
        "late_payment_count":0,"days_past_due":0,"payment_cycling":0,"new_loan_inquiries":0,
        "loan_stacking":0,"emi_to_income_ratio":0.07,"debt_acceleration_velocity":0.0,"funding_source_dependency":0.0},
}

def build_customer(inp):
    inc=max(1,inp["monthly_income"]); inc_lm=inp.get("income_last_month",inc)
    emi=inp["monthly_emi"]; debt=inp["total_outstanding_debt"]; stk=inp["loan_stacking"]
    return {**inp,"income_last_month":float(inc_lm),
            "income_drop_ratio":round(max(0,(inc-inc_lm)/inc),4),
            "debt_to_income":round(debt/max(1,inc*12),4),
            "emi_to_income_ratio":round(emi/max(1,inc_lm),4),
            "new_loan_inquiries":2 if stk else 0,
            "avg_monthly_spend":float(inc*inp.get("spending_spike_ratio",1.0)*0.5),
            "debt_acceleration_velocity":0.1 if stk else 0.01,
            "funding_source_dependency":float(inp.get("payment_cycling",0))*inp.get("spending_spike_ratio",1.0)}

st.sidebar.markdown("## 🏦 EarlyAssist\n*Pre-Delinquency AI Engine*")
st.sidebar.divider()
page = st.sidebar.radio("Navigate",[
    "🎯 Risk Assessment","💡 What-If Scenarios","📈 Risk Timeline",
    "🕸️ Network Risk","📊 Monitoring & Drift","✅ Approval Queue","ℹ️ About"])
st.sidebar.divider()
demo_sel = st.sidebar.selectbox("Load Demo Customer",["Custom","High Risk","Medium Risk","Low Risk"])
preset = {"High Risk":DEMOS["DEMO_HIGH"],"Medium Risk":DEMOS["DEMO_MED"],"Low Risk":DEMOS["DEMO_LOW"]}.get(demo_sel)

# ── PAGE 1: RISK ASSESSMENT ───────────────────────────────────────────────────
if page == "🎯 Risk Assessment":
    st.markdown('<div class="main-header"><h2 style="margin:0">🏦 Barclays EarlyAssist</h2><p style="margin:0;opacity:0.85">Pre-Delinquency Detection & Customer Support Engine</p></div>', unsafe_allow_html=True)
    if not models_ok: st.error(f"Run `python -m models.train_models` first.\n{model_err}"); st.stop()

    def _g(k,d): return preset.get(k,d) if preset else d
    with st.expander("📋 Customer Data Input", expanded=not preset):
        c1,c2,c3 = st.columns(3)
        with c1:
            st.subheader("👤 Demographics & Income")
            cid=st.text_input("Customer ID",_g("customer_id","CUST12345"))
            age=st.slider("Age",18,80,_g("age",35))
            emp=st.selectbox("Employment",["Salaried","Self-Employed","Contract","Unemployed"],
                             index=["Salaried","Self-Employed","Contract","Unemployed"].index(_g("employment_type","Salaried")))
            m_inc=st.number_input("Monthly Income (₹)",0,500000,_g("monthly_income",60000),1000)
            inc_lm=st.number_input("Income Last Month (₹)",0,500000,_g("income_last_month",58000),1000)
        with c2:
            st.subheader("💳 Loans & Credit")
            c_score=st.slider("Credit Score",300,850,_g("credit_score",700))
            loans=st.slider("Active Loans",0,8,_g("active_loans",1))
            debt=st.number_input("Total Debt (₹)",0,5000000,_g("total_outstanding_debt",200000),10000)
            emi=st.number_input("Monthly EMI (₹)",0,100000,_g("monthly_emi",6000),500)
            savings=st.number_input("Savings (₹)",0,2000000,_g("savings_balance",80000),5000)
        with c3:
            st.subheader("⚠️ Behaviour Signals")
            late_p=st.slider("Late Payments (6m)",0,6,_g("late_payment_count",0))
            dpd=st.slider("Days Past Due",0,44,_g("days_past_due",0))
            cyc=st.toggle("Payment Cycling",value=bool(_g("payment_cycling",False)))
            stk=st.toggle("Loan Stacking",value=bool(_g("loan_stacking",False)))
            sp_ratio=st.slider("Spending Spike Ratio",0.5,3.0,float(_g("spending_spike_ratio",1.0)),0.05)
            sav_dep=st.slider("Savings Depletion Rate",0.0,1.0,float(_g("savings_depletion_rate",0.05)),0.01)

    customer = build_customer({"customer_id":cid,"age":age,"employment_type":emp,
        "monthly_income":float(m_inc),"income_last_month":float(inc_lm),"credit_score":c_score,
        "active_loans":loans,"total_outstanding_debt":float(debt),"monthly_emi":float(emi),
        "savings_balance":float(savings),"savings_depletion_rate":sav_dep,"spending_spike_ratio":sp_ratio,
        "late_payment_count":late_p,"days_past_due":dpd,"payment_cycling":int(cyc),"loan_stacking":int(stk)})

    run = st.button("🔍 Run Full Assessment", type="primary", use_container_width=True) or bool(preset)
    if run:
        with st.spinner("Running AI assessment …"):
            risk=M["scorer"].score(customer)
            exp=M["explainer"].explain(customer,risk.risk_score,risk.risk_category)
            factors=[f.__dict__ for f in exp.top_factors]
            plan=M["engine"].recommend(customer,risk.risk_score,risk.risk_category,factors)
        st.divider()
        col1,col2,col3=st.columns([1.4,1,1.2])
        with col1: st.plotly_chart(gauge(risk.risk_score,risk.risk_category),use_container_width=True)
        with col2:
            cat=risk.risk_category
            st.markdown(f'<div class="risk-{cat.lower()}"><h4>{remoji(cat)} {cat} Risk</h4><b>Score:</b> {risk.risk_score}/100<br><b>Probability:</b> {risk.risk_probability:.1%}<br><b>XGBoost:</b> {risk.model_votes["xgboost"]:.3f}<br><b>LightGBM:</b> {risk.model_votes["lightgbm"]:.3f}<br><b>Review:</b> {"⚠️ Yes" if risk.requires_human_review else "✅ No"}</div>',unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="card"><h4>AI Summary</h4><p style="font-size:0.85em;color:#4A5568">{exp.summary_text}</p></div>',unsafe_allow_html=True)
        st.plotly_chart(shap_chart(exp.to_dict()["top_factors"]),use_container_width=True)
        with st.expander("📝 Factor Narratives"):
            for f in exp.top_factors:
                icon="🔴" if f.direction=="increases_risk" else "🟢"
                st.markdown(f"**{icon} {f.label}** *(SHAP {f.shap_value:+.3f})*"); st.caption(f.narrative)
        st.divider(); st.subheader("🎯 Intervention Plan")
        tier_clr={"auto":C_LOW,"human_review":C_MEDIUM,"critical":C_HIGH}.get(plan.governance_tier,"#6B7280")
        st.markdown(f"**Governance:** <span style='color:{tier_clr};font-weight:bold'>{plan.governance_tier.upper()}</span>",unsafe_allow_html=True)
        if plan.requires_human_approval:
            st.markdown('<div class="human-gate">',unsafe_allow_html=True)
            st.warning("⚠️ Human approval required before sending this intervention.")
            ca,cb=st.columns(2)
            if ca.button("✅ Approve",type="primary"): M["logger"].log_human_decision(0,customer["customer_id"],"approved",reviewer_id="dashboard"); st.success("Approved! ✅")
            if cb.button("❌ Reject"): M["logger"].log_human_decision(0,customer["customer_id"],"rejected",reviewer_id="dashboard"); st.info("Rejected.")
            st.markdown('</div>',unsafe_allow_html=True)
        else:
            st.markdown('<div class="approved">✅ Auto-approved — can proceed immediately.</div>',unsafe_allow_html=True)
        pa=plan.primary_action
        st.markdown(f'<div class="action-card"><h4>📋 {pa.action_id}</h4><b>Type:</b> {pa.type} | <b>Channel:</b> {pa.channel} | <b>Urgency:</b> {pa.urgency.upper()}<br><br>{pa.description}<br><br><em style="background:#F8FAFC;padding:8px;display:block;border-radius:6px;margin-top:6px">📨 {pa.message_preview}</em></div>',unsafe_allow_html=True)
        try:
            M["logger"].log_prediction(customer["customer_id"],risk.risk_score,risk.risk_probability,risk.risk_category,risk.model_votes,factors,plan.to_dict(),"streamlit")
            st.session_state["last_customer"]=customer; st.session_state["last_risk"]=risk.to_dict()
        except Exception: pass

# ── PAGE 2: WHAT-IF ───────────────────────────────────────────────────────────
elif page == "💡 What-If Scenarios":
    st.header("💡 What-If Scenario Analysis")
    st.caption("Which actions would reduce this customer's risk the most?")
    if not models_ok: st.error("Run train_models first"); st.stop()
    customer=preset or st.session_state.get("last_customer",DEMOS["DEMO_HIGH"])
    risk_d=st.session_state.get("last_risk",{})
    st.info(f"Analysing **{customer.get('customer_id')}** | Current score: **{risk_d.get('risk_score','?')}/100**")
    with st.spinner("Running what-if analysis …"):
        report=M["whatif"].analyse(customer,original_score=risk_d.get("risk_score"),original_category=risk_d.get("risk_category"))
    st.success(report.recommendation_summary)
    best_sc = report.best_single_action
    c1,c2,c3=st.columns(3)
    c1.metric("Current Score",f"{report.original_score}/100")
    c2.metric("Best Single Action",f"{best_sc.new_score if best_sc else report.original_score}/100",
              delta=f"-{best_sc.score_reduction if best_sc else 0} pts",delta_color="inverse")
    c3.metric("Top-3 Combined",f"{report.combined_estimate}/100",
              delta=f"-{report.original_score-report.combined_estimate} pts",delta_color="inverse")
    st.divider()
    if report.top_scenarios:
        fig=go.Figure(go.Bar(x=[-s.score_reduction for s in report.top_scenarios],
                             y=[s.action[:35] for s in report.top_scenarios],orientation="h",
                             marker_color=[C_LOW]*len(report.top_scenarios),
                             text=[f"-{s.score_reduction} pts ({s.pct_improvement:.0f}%)" for s in report.top_scenarios],
                             textposition="outside"))
        fig.update_layout(title="<b>Risk Reduction by Action</b>",xaxis_title="Points Saved",
                          height=360,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("📋 Improvement Roadmap")
    for sc in report.top_scenarios:
        fe={"immediate":"🟢","short_term":"🟡","medium_term":"🔴"}.get(sc.feasibility,"⚪")
        oi={"customer":"👤","bank":"🏦","both":"🤝"}.get(sc.owner,"")
        st.markdown(f'<div class="scenario-card"><b>#{sc.rank} {sc.action}</b> | Score: <b>{sc.original_score}→{sc.new_score}</b> (<span style="color:{C_LOW}">-{sc.score_reduction} pts</span>) | {fe} {sc.feasibility.replace("_"," ")} | {oi} {sc.owner}<br><small style="color:#6B7280">{sc.narrative}</small></div>',unsafe_allow_html=True)

# ── PAGE 3: TIMELINE ──────────────────────────────────────────────────────────
elif page == "📈 Risk Timeline":
    st.header("📈 12-Month Risk Score Timeline")
    if not models_ok: st.error("Run train_models first"); st.stop()
    customer=preset or st.session_state.get("last_customer",DEMOS["DEMO_MED"])
    c1,c2,c3=st.columns(3)
    scenario=c1.selectbox("Scenario",["gradual_stress","sudden_shock","stacking_trap","success_story","random_walk"])
    months=c2.slider("Months",6,24,12)
    live_mode=c3.toggle("🔴 Live Stream",value=False)
    if st.button("▶️ Run Simulation",type="primary"):
        with st.spinner("Simulating …"):
            timeline=M["stream"].simulate(customer,months=months,scenario=scenario)
        df=M["stream"].to_dataframe(timeline)
        if live_mode:
            sp=st.empty(); cp=st.empty(); live_df=pd.DataFrame(columns=df.columns)
            for _,row in df.iterrows():
                live_df=pd.concat([live_df,pd.DataFrame([row])],ignore_index=True)
                cat=row["risk_category"]
                sp.markdown(f'<div class="risk-{cat.lower()}"><h3>{remoji(cat)} Month {int(row["month"])}: {row["date"]} — Score: <b>{int(row["risk_score"])}/100</b></h3><p>{row["event_label"]}</p></div>',unsafe_allow_html=True)
                fig=go.Figure(); fig.add_trace(go.Scatter(x=live_df["date"],y=live_df["risk_score"],mode="lines+markers",line_color="#065A82",line_width=3))
                fig.add_hline(y=60,line_dash="dash",line_color=C_HIGH); fig.add_hline(y=30,line_dash="dash",line_color=C_MEDIUM)
                fig.update_layout(height=280,paper_bgcolor="rgba(0,0,0,0)",yaxis=dict(range=[0,105])); cp.plotly_chart(fig,use_container_width=True)
                time.sleep(0.4)
        else:
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=df["date"],y=df["risk_score"],mode="lines+markers",line_color="#065A82",line_width=3,
                                     marker=dict(size=10,color=[rcolor(c) for c in df["risk_category"]]),
                                     text=df["event_label"],hovertemplate="%{x}: %{y}<br>%{text}"))
            events=df[df["event"]!="normal"]
            for _,ev in events.iterrows():
                fig.add_annotation(x=ev["date"],y=ev["risk_score"],text=ev["event_label"],showarrow=True,arrowhead=2,font=dict(size=9))
            fig.add_hrect(y0=60,y1=105,fillcolor="#FEE2E2",opacity=0.3,line_width=0)
            fig.add_hrect(y0=30,y1=60,fillcolor="#FEF9C3",opacity=0.3,line_width=0)
            fig.add_hrect(y0=0,y1=30,fillcolor="#DCFCE7",opacity=0.3,line_width=0)
            fig.add_hline(y=60,line_dash="dash",line_color=C_HIGH,annotation_text="High Risk")
            fig.add_hline(y=30,line_dash="dash",line_color=C_MEDIUM,annotation_text="Medium Risk")
            fig.update_layout(title=f"<b>Risk Timeline — {scenario.replace('_',' ').title()}</b>",height=420,
                              paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#F8FAFC",yaxis=dict(range=[0,105]))
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(df[["month","date","risk_score","risk_category","event_label"]],use_container_width=True)

# ── PAGE 4: NETWORK ───────────────────────────────────────────────────────────
elif page == "🕸️ Network Risk":
    st.header("🕸️ Network Risk Analysis")
    st.caption("Detect hidden community risk through co-borrower connections.")
    if not models_ok: st.error("Run train_models first"); st.stop()
    customer=preset or st.session_state.get("last_customer",DEMOS["DEMO_HIGH"])
    st.info(f"Target: **{customer.get('customer_id')}**")
    if st.button("🕸️ Run Network Analysis",type="primary"):
        with st.spinner("Building customer graph …"):
            from utils.graph_network import NetworkRiskEngine
            engine=M["network"]
            graph=NetworkRiskEngine.build_demo_graph(customer)
            result=engine.score_with_network(customer,graph)
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Individual Score",f"{result.base_score}/100")
        c2.metric("Network-Adjusted",f"{result.network_score}/100",delta=f"+{result.amplification}",delta_color="inverse")
        c3.metric("Cluster Size",f"{result.cluster_size} customers")
        c4.metric("Community Avg",f"{result.cluster_avg_risk:.1f}/100")
        css="risk-high" if result.community_alert else "risk-low"
        st.markdown(f'<div class="{css}" style="margin-top:1rem"><h4>{"⚠️ Community-Level Stress Detected" if result.community_alert else "✅ No Community Alert"}</h4><p>{result.narrative}</p></div>',unsafe_allow_html=True)

# ── PAGE 5: MONITORING ────────────────────────────────────────────────────────
elif page == "📊 Monitoring & Drift":
    st.header("📊 Monitoring Dashboard & Drift Detection")
    stats=M["logger"].feedback_summary(); recent=M["logger"].recent_predictions(limit=30)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Total Predictions",stats.get("total_predictions",0))
    c2.metric("High Risk",stats.get("high_risk_count",0))
    c3.metric("Human Approved",stats.get("human_approved_count",0))
    c4.metric("Confirmed Defaults",stats.get("confirmed_defaults",0))
    tab1,tab2=st.tabs(["📋 Recent Predictions","📉 Drift Detection"])
    with tab1:
        if recent:
            df=pd.DataFrame(recent)
            if "risk_category" in df.columns:
                fig=px.pie(df["risk_category"].value_counts().reset_index(),values="count",names="risk_category",
                           color="risk_category",color_discrete_map={"High":C_HIGH,"Medium":C_MEDIUM,"Low":C_LOW},title="Risk Distribution")
                st.plotly_chart(fig,use_container_width=True)
            show=[c for c in ["customer_id","risk_score","risk_category","risk_probability","created_at"] if c in df.columns]
            st.dataframe(df[show],use_container_width=True)
        else: st.info("No predictions yet.")
    with tab2:
        st.subheader("Population Stability Index (PSI)")
        severity=st.slider("Simulate drift severity",0.0,1.0,0.4,0.05)
        if st.button("🔍 Run Drift Detection"):
            with st.spinner("Computing PSI …"):
                from analysis.drift_detector import DriftDetector
                d=DriftDetector()
                try: d.load_baseline_from_csv("data/customers.csv")
                except:
                    from data.simulate_data import simulate_customers
                    d.set_baseline(simulate_customers(3000))
                current=DriftDetector.simulate_drift(d.baseline_df,severity=severity)
                rep=d.analyse(current)
            c1,c2,c3,c4=st.columns(4)
            c1.metric("Overall PSI",f"{rep.overall_psi:.4f}"); c2.metric("Stable",rep.stable_count)
            c3.metric("Warning",rep.warning_count); c4.metric("Drift",rep.drift_count)
            if rep.retrain_recommended: st.error("⚠️ Retraining Recommended — Significant drift detected.")
            else: st.success("✅ Model stable — no retraining needed yet.")
            rows=[{"Feature":r.feature,"PSI":round(r.psi_score,4),"Status":f"{r.status_emoji} {r.status}",
                   "Baseline Mean":round(r.baseline_mean,4),"Current Mean":round(r.current_mean,4),"Shift %":f"{r.mean_shift_pct:+.1f}%"}
                  for r in rep.feature_results]
            st.dataframe(pd.DataFrame(rows),use_container_width=True)
            feat_names=[r.feature[:20] for r in rep.feature_results]
            psi_vals=[r.psi_score for r in rep.feature_results]
            bar_colors=[C_LOW if r.status=="stable" else C_MEDIUM if r.status=="warning" else C_HIGH for r in rep.feature_results]
            fig=go.Figure(go.Bar(x=feat_names,y=psi_vals,marker_color=bar_colors,text=[f"{v:.3f}" for v in psi_vals],textposition="outside"))
            fig.add_hline(y=0.10,line_dash="dash",line_color=C_MEDIUM,annotation_text="Warning")
            fig.add_hline(y=0.20,line_dash="dash",line_color=C_HIGH,annotation_text="Drift")
            fig.update_layout(title="Feature PSI Scores",xaxis_tickangle=-35,height=380,paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig,use_container_width=True)

# ── PAGE 6: APPROVAL QUEUE ────────────────────────────────────────────────────
elif page == "✅ Approval Queue":
    st.header("✅ Human-in-the-Loop Approval Queue")
    pending=M["logger"].pending_approvals()
    if not pending: st.success("🎉 All caught up — no pending approvals!")
    else:
        st.warning(f"⚠️ {len(pending)} case(s) pending review")
        for case in pending:
            with st.expander(f"🔴 {case['customer_id']} — Score: {case['risk_score']}/100 ({case['risk_category']})"):
                st.caption(f"Logged: {case['created_at']}")
                dec=st.radio("Decision",["approved","rejected","modified"],key=f"d_{case['id']}",horizontal=True)
                notes=st.text_input("Notes",key=f"n_{case['id']}")
                if st.button("Submit",key=f"s_{case['id']}",type="primary"):
                    M["logger"].log_human_decision(case["id"],case["customer_id"],dec,reviewer_id="dashboard_reviewer",notes=notes)
                    st.success("Decision recorded!"); st.rerun()

# ── PAGE 7: ABOUT ─────────────────────────────────────────────────────────────
elif page == "ℹ️ About":
    st.header("ℹ️ About EarlyAssist")
    st.markdown("""
    ### Barclays EarlyAssist — Pre-Delinquency Detection Engine
    **Team SarvaConquerors** | VIT Pune | ZerveHack 2026

    `Predict → Explain → Segment → Govern → Intervene → Monitor → Learn`

    | Module | Technology |
    |--------|-----------|
    | Data Pipeline | Synthetic simulation, 27 engineered features |
    | ML Models | XGBoost + LightGBM + Attention Ensemble |
    | Explainability | SHAP TreeExplainer |
    | What-If Engine | Perturbation-based improvement scenarios |
    | Stream Simulator | Month-by-month risk evolution (5 scenarios) |
    | Network Risk | Co-borrower graph with community amplification |
    | Drift Detection | PSI-based feature monitoring |
    | Report Generator | Self-contained HTML audit report |
    | Human-in-Loop | Approval gate for High/Medium risk |
    | API | FastAPI — 8 production endpoints |
    | Logging | SQLite audit trail + feedback loop |
    """)
