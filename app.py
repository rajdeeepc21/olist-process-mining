
import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Olist Process Mining Simulator", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("olist_master_clean.csv")
    delivered = df[
        (df["order_status"] == "delivered")
        & df["delay_vs_est_days"].notna()
        & df["seller_handling_days"].notna()
        & df["carrier_transit_days"].notna()
        & (df["seller_handling_days"] >= 0)
        & (df["carrier_transit_days"] >= 0)
    ].copy()

    def bucket_delay(d):
        if d <= 0:
            return "On-Time / Early"
        elif d <= 3:
            return "1-3 Days Late"
        elif d <= 7:
            return "4-7 Days Late"
        else:
            return "8+ Days Late"

    delivered["delay_bucket"] = delivered["delay_vs_est_days"].apply(bucket_delay)
    delivered["is_low_review"] = delivered["review_score"].isin([1, 2])
    return df, delivered


raw_df, deliv_df = load_data()

# Compute empirical review benchmarks directly from Olist data
bucket_order = ["On-Time / Early", "1-3 Days Late", "4-7 Days Late", "8+ Days Late"]
rev_only = deliv_df[deliv_df["review_score"].notna()]
bucket_stats = (
    rev_only.groupby("delay_bucket")
    .agg(avg_score=("review_score", "mean"), low_star_rate=("is_low_review", "mean"))
    .reindex(bucket_order)
)
score_map = bucket_stats["avg_score"].to_dict()
low_rate_map = bucket_stats["low_star_rate"].to_dict()

st.title("Olist Fulfillment Bottleneck & SLA Simulator")
st.caption(
    "Working model built from Olist event-log process mining (2016–2018 orders). "
    "Use the sidebar to test operational interventions live."
)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Filter Orders")
top_lanes = ["All Lanes"] + deliv_df["lane"].value_counts().head(25).index.tolist()
sel_lane = st.sidebar.selectbox("Seller -> Customer Lane", top_lanes)

pay_options = ["All"] + sorted(deliv_df["payment_type"].dropna().unique().tolist())
sel_pay = st.sidebar.selectbox("Payment Type", pay_options)

st.sidebar.header("2. Intervention Levers")
seller_cut = st.sidebar.slider("Cut Seller Handling Delay (%)", 0, 50, 20, step=5)
carrier_cut = st.sidebar.slider("Cut Carrier Transit Delay (%)", 0, 40, 15, step=5)

st.sidebar.header("3. Cost Assumption (Editable)")
cost_per_ticket = st.sidebar.number_input(
    "Illustrative Cost per 1-2 Star Order (BRL)",
    min_value=5.0,
    max_value=500.0,
    value=45.0,
    step=5.0,
    help="Olist does not publish internal support/refund unit costs; adjust to test sensitivity.",
)

# Apply filters
flt = deliv_df.copy()
if sel_lane != "All Lanes":
    flt = flt[flt["lane"] == sel_lane]
if sel_pay != "All":
    flt = flt[flt["payment_type"] == sel_pay]

if flt.empty:
    st.warning("No delivered orders match the selected filters.")
    st.stop()

# Order-level delay simulation
reduction = (
    flt["seller_handling_days"] * (seller_cut / 100.0)
    + flt["carrier_transit_days"] * (carrier_cut / 100.0)
)
flt["sim_delay"] = flt["delay_vs_est_days"] - reduction
flt["sim_cycle"] = flt["total_cycle_days"] - reduction


def bucket_sim(d):
    if d <= 0:
        return "On-Time / Early"
    elif d <= 3:
        return "1-3 Days Late"
    elif d <= 7:
        return "4-7 Days Late"
    else:
        return "8+ Days Late"


flt["sim_bucket"] = flt["sim_delay"].apply(bucket_sim)

curr_late_pct = (flt["delay_vs_est_days"] > 0).mean() * 100
sim_late_pct = (flt["sim_delay"] > 0).mean() * 100
curr_cycle = flt["total_cycle_days"].mean()
sim_cycle = flt["sim_cycle"].mean()

flt_rev = flt[flt["review_score"].notna()].copy()
if not flt_rev.empty:
    curr_avg_rev = flt_rev["review_score"].mean()
    base_bench_rev = flt_rev["delay_bucket"].map(score_map).mean()
    sim_avg_rev = flt_rev["sim_bucket"].map(score_map).mean()
    rev_lift = sim_avg_rev - base_bench_rev
    base_low = flt_rev["delay_bucket"].map(low_rate_map).sum()
    sim_low = flt_rev["sim_bucket"].map(low_rate_map).sum()
    avoided_low = max(0.0, base_low - sim_low)
    est_savings = avoided_low * cost_per_ticket
else:
    curr_avg_rev, rev_lift, avoided_low, est_savings = 0.0, 0.0, 0.0, 0.0

# --- TOP KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delivered Orders (Filtered)", f"{len(flt):,}")
c2.metric("Avg Cycle Time", f"{sim_cycle:.1f} days", f"{sim_cycle - curr_cycle:+.1f} days", delta_color="inverse")
c3.metric("Late Delivery Rate", f"{sim_late_pct:.1f}%", f"{sim_late_pct - curr_late_pct:+.1f} pp", delta_color="inverse")
c4.metric("Est. Review Lift", f"{curr_avg_rev + rev_lift:.2f} ★", f"{rev_lift:+.2f} ★")

st.divider()

tab1, tab2, tab3 = st.tabs(["Bottleneck Diagnostics", "Process Map & Variants", "As-Is vs To-Be ROI"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Where Time Is Spent (Avg Days)")
        stage_df = pd.DataFrame({
            "Stage": ["Payment Approval", "Seller Handling", "Carrier Transit"],
            "Avg Days": [
                (flt["approval_hrs"].clip(lower=0) / 24).mean(),
                flt["seller_handling_days"].mean(),
                flt["carrier_transit_days"].mean(),
            ],
        })
        fig_stage = px.bar(stage_df, x="Stage", y="Avg Days", text_auto=".2f", color="Stage")
        fig_stage.update_layout(showlegend=False)
        st.plotly_chart(fig_stage, width="stretch")

    with right:
        st.subheader("Late Delivery vs Review Cliff")
        if not flt_rev.empty:
            cliff = (
                flt_rev.groupby("delay_bucket")
                .agg(Avg_Rating=("review_score", "mean"), Orders=("order_id", "count"))
                .reindex(bucket_order)
                .dropna()
                .reset_index()
            )
            fig_cliff = px.bar(
                cliff,
                x="delay_bucket",
                y="Avg_Rating",
                text_auto=".2f",
                color="Avg_Rating",
                color_continuous_scale="RdYlGn",
                range_y=[0, 5.2],
            )
            st.plotly_chart(fig_cliff, width="stretch")

    st.subheader("Top 10 Worst Lanes (min. 30 orders)")
    lane_summary = (
        deliv_df.groupby("lane")
        .agg(
            Orders=("order_id", "count"),
            Seller_Days=("seller_handling_days", "mean"),
            Carrier_Days=("carrier_transit_days", "mean"),
            Late_Pct=("delay_vs_est_days", lambda s: (s > 0).mean() * 100),
            Avg_Review=("review_score", "mean"),
        )
        .query("Orders >= 30")
        .sort_values("Late_Pct", ascending=False)
        .head(10)
        .round(2)
        .reset_index()
    )
    st.dataframe(lane_summary, width="stretch", hide_index=True)

with tab2:
    st.subheader("Discovered Performance DFG (Average Wait Between Activities)")
    if os.path.exists("olist_perf_dfg.png"):
        st.image("olist_perf_dfg.png", width="stretch")
    else:
        st.info("Upload olist_perf_dfg.png to the same folder to show the process map here.")

    if os.path.exists("olist_variants.csv"):
        st.subheader("Top 10 Process Variants (Real Order Sequences)")
        st.dataframe(pd.read_csv("olist_variants.csv"), width="stretch", hide_index=True)

    if os.path.exists("olist_ideal_petri_net.png"):
        with st.expander("View Happy-Path Petri Net (Inductive Miner Reference Model)"):
            st.image("olist_ideal_petri_net.png", width="stretch")

with tab3:
    st.subheader("Simulated Impact Summary (Filtered Dataset Period)")
    curr_late_cnt = int((flt["delay_vs_est_days"] > 0).sum())
    sim_late_cnt = int((flt["sim_delay"] > 0).sum())
    summary = pd.DataFrame({
        "Metric": [
            "Late Delivered Orders",
            "Late Delivery Rate (%)",
            "Average Total Cycle (days)",
            "Est. 1-2 Star Orders (historical bucket avg)",
            "Est. 1-2 Star Orders Avoided",
            "Est. Support/Refund Cost Saved (BRL)",
        ],
        "Current (As-Is)": [
            f"{curr_late_cnt:,}",
            f"{curr_late_pct:.2f}%",
            f"{curr_cycle:.2f}",
            f"{base_low:,.0f}" if not flt_rev.empty else "N/A",
            "-",
            "-",
        ],
        "Simulated (To-Be)": [
            f"{sim_late_cnt:,}",
            f"{sim_late_pct:.2f}%",
            f"{sim_cycle:.2f}",
            f"{sim_low:,.0f}" if not flt_rev.empty else "N/A",
            f"{avoided_low:,.0f}",
            f"BRL {est_savings:,.0f}",
        ],
    })
    st.dataframe(summary, width="stretch", hide_index=True)
    st.caption(
        "Methodology note: Review lift and avoided 1-2 star orders map each order's simulated delay bucket "
        "to Olist's historical bucket averages (observational benchmark, not a guaranteed causal outcome). "
        "Cost savings depend directly on the editable unit-cost assumption in the sidebar."
    )
