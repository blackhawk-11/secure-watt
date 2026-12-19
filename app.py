import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from modules.simulation import SCENARIOS, make_demo_data, inject_scenario
from modules.detectors import analyze_anomalies, verify_reading_stream
from modules.live import get_tapo_reading, discover_tapo_devices, build_live_record

st.set_page_config(page_title="Secure Watt", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: rgba(120, 120, 120, 0.08);
    padding: 14px;
    border-radius: 12px;
    border: 1px solid rgba(120, 120, 120, 0.15);
}
.hero {
    padding: 20px 24px;
    border-radius: 16px;
    background: linear-gradient(110deg, #0f172a, #164e63);
    color: white;
    margin-bottom: 0.75rem;
}
.hero h1 {margin: 0; font-size: 2rem;}
.hero-sub {font-size: 1rem; opacity: 0.92; margin-top: 4px;}
.small-muted {color: #cbd5e1; font-size: 0.85rem; margin-top: 4px;}
</style>
""", unsafe_allow_html=True)

SECURITY_GUIDANCE = {
    "Replay Attack": "Reject out-of-order packets, enforce strict monotonic sequence checks, and inspect the local network for spoofing.",
    "Tampered Readings": "Discard unsigned or altered telemetry immediately and rotate the gateway signing key.",
    "Physics Mismatch": "Cross-check reported power against cumulative energy counters; flag the device stream as untrusted.",
    "Missing Packets": "Check Wi-Fi signal strength between the smart plug and gateway, and verify no packet dropping is occurring.",
    "Missing Sensor Value": "Check whether the smart plug firmware timed out while reading its internal power sensor.",
    "Duplicate Readings": "Deduplicate repeated packets at the gateway and check for network retransmission loops or injection.",
}


def lock_baseline_callback(baseline_w, baseline_scale):
    """Freeze the current learned baseline for stable live anomaly demos."""
    st.session_state.locked_baseline_w = baseline_w
    st.session_state.locked_baseline_scale = baseline_scale


def unlock_baseline_callback():
    """Return to automatic baseline learning."""
    st.session_state.locked_baseline_w = None
    st.session_state.locked_baseline_scale = None


def build_power_chart(df, ai_result, title, time_format="%H:%M"):
    """Build an interactive Plotly power graph with AI and cybersecurity overlays."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["power_w"],
            mode="lines+markers",
            name="Power stream (W)",
            line=dict(color="#0ea5e9", width=2.5),
            marker=dict(size=5),
            customdata=df[["sequence", "AI status", "Security flag"]],
            hovertemplate=(
                f"<b>Time:</b> %{{x|{time_format}}}<br>"
                "<b>Power:</b> %{y:.1f} W<br>"
                "<b>Seq #:</b> %{customdata[0]}<br>"
                "<b>AI:</b> %{customdata[1]} | <b>Security:</b> %{customdata[2]}<extra></extra>"
            ),
        )
    )

    if ai_result["baseline_w"] is not None:
        is_locked = ai_result.get("baseline_locked", False)
        line_color = "#22c55e" if is_locked else "#94a3b8"
        label = (
            f"Locked Baseline ({ai_result['baseline_w']:.1f} W)"
            if is_locked
            else f"Baseline (~{ai_result['baseline_w']:.1f} W)"
        )
        fig.add_hline(
            y=ai_result["baseline_w"],
            line_dash="dash",
            line_color=line_color,
            annotation_text=label,
            annotation_position="top left",
        )

    anomalies_df = df[df["AI status"] == "Anomaly"]
    if not anomalies_df.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies_df["timestamp"],
                y=anomalies_df["power_w"],
                mode="markers",
                name="AI Anomaly",
                marker=dict(color="#ef4444", size=12, symbol="x", line=dict(width=2)),
                hovertemplate=f"<b>AI ANOMALY</b><br>Time: %{{x|{time_format}}}<br>Power: %{{y:.1f}} W<extra></extra>",
            )
        )

    sec_plot_df = df[(df["Security flag"] == "Flagged") & (df["power_w"].notna())]
    if not sec_plot_df.empty:
        fig.add_trace(
            go.Scatter(
                x=sec_plot_df["timestamp"],
                y=sec_plot_df["power_w"],
                mode="markers",
                name="Security Alert",
                marker=dict(
                    color="#f59e0b",
                    size=13,
                    symbol="diamond-open",
                    line=dict(width=2.5, color="#f59e0b"),
                ),
                hovertemplate=f"<b>SECURITY ALERT</b><br>Time: %{{x|{time_format}}}<br>Power: %{{y:.1f}} W<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Power (W)",
        height=370,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_analysis_panels(df, ai_result, security):
    """Render side-by-side AI anomaly and Cybersecurity alert explanations."""
    anomalies_df = df[df["AI status"] == "Anomaly"]
    left, right = st.columns(2)

    with left:
        st.markdown("#### AI Energy Anomaly Analysis")
        st.caption(f"Engine: {ai_result['model_used']}")
        if not anomalies_df.empty:
            st.error(f"{len(anomalies_df)} abnormal power reading(s) detected.")
            st.dataframe(
                anomalies_df[["sequence", "timestamp", "power_w", "AI explanation"]],
                use_container_width=True,
                hide_index=True,
            )
        elif ai_result["baseline_w"] is None:
            valid_count = int(df["power_w"].notna().sum())
            st.info(
                f"Learning normal appliance baseline ({valid_count}/10 readings collected). "
                "Keep the appliance steady for a few seconds until the baseline locks in."
            )
        else:
            st.success("No abnormal power consumption detected in this stream.")

        if (df["AI status"] == "Missing").any():
            st.info(
                "Missing power value(s) were kept separate from AI anomaly scoring "
                "and routed to the Cybersecurity & Data Integrity monitor."
            )

    with right:
        st.markdown("#### Cybersecurity & Integrity Monitor")
        st.caption("Blind inspection: SHA-256 signatures, sequence order, timestamps, and power-vs-energy physics")
        if security["events"]:
            for ev in security["events"]:
                sev = ev["severity"].upper()
                guidance = SECURITY_GUIDANCE.get(ev["type"], "Investigate device connectivity and stream integrity.")
                message = (
                    f"**[{sev}] {ev['title']}**\n\n"
                    f"{ev['details']}\n\n"
                    f"**Recommended action:** {guidance}"
                )
                if ev["severity"] in ("Critical", "High"):
                    st.error(message)
                else:
                    st.warning(message)
        else:
            st.success(
                "All stream integrity checks passed — SHA-256 signatures, sequence numbers, "
                "timestamps, and energy counters are consistent."
            )


# Initialize session state
if "sim_scenario" not in st.session_state:
    st.session_state.sim_scenario = SCENARIOS[0]
if "sim_seed" not in st.session_state:
    st.session_state.sim_seed = 12
if "demo_df" not in st.session_state:
    st.session_state.demo_df = inject_scenario(
        make_demo_data(seed=st.session_state.sim_seed),
        st.session_state.sim_scenario,
    )
if "live_history" not in st.session_state:
    st.session_state.live_history = []
if "live_polling" not in st.session_state:
    st.session_state.live_polling = False
if "live_status" not in st.session_state:
    st.session_state.live_status = "Waiting for a verified physical Tapo P110 connection."
if "live_last_error" not in st.session_state:
    st.session_state.live_last_error = None
if "live_last_meta" not in st.session_state:
    st.session_state.live_last_meta = None
if "discovered_devices" not in st.session_state:
    st.session_state.discovered_devices = []
if "live_host" not in st.session_state:
    st.session_state.live_host = ""
if "locked_baseline_w" not in st.session_state:
    st.session_state.locked_baseline_w = None
if "locked_baseline_scale" not in st.session_state:
    st.session_state.locked_baseline_scale = None

st.markdown(
    '<div class="hero">'
    '<h1>⚡ SECURE WATT</h1>'
    '<div class="hero-sub">AI-Powered Smart Energy Monitoring & Cybersecurity System</div>'
    '<div class="small-muted">DSCE IDT Prototype • Strict separation between Live Hardware and Simulation Lab</div>'
    '</div>',
    unsafe_allow_html=True,
)

mode = st.radio(
    "OPERATING MODE",
    ["Simulation Lab", "Live Monitoring"],
    horizontal=True,
    help="Simulation Lab uses clearly labelled synthetic test data. Live Monitoring reads only from a real physical Tapo smart plug.",
)

# Pause live polling automatically if the user switches back to Simulation Lab
if mode != "Live Monitoring" and st.session_state.live_polling:
    st.session_state.live_polling = False

# ==============================================================================
# MODE 1: LIVE MONITORING (REAL HARDWARE ONLY)
# ==============================================================================
if mode == "Live Monitoring":
    st.subheader("Live Appliance Monitoring (Real Hardware Only)")
    st.info(
        "LIVE HARDWARE MODE — Displays only genuine measurements from a physical Tapo P110 smart plug "
        "on your local Wi-Fi network. No simulated data is ever mixed into this view."
    )

    with st.expander("Tapo P110 Connection & Wi-Fi Scanner", expanded=not bool(st.session_state.live_history)):
        col_ip, col_user, col_pass, col_int = st.columns([2, 2, 2, 1.3])
        with col_ip:
            host = st.text_input(
                "Tapo Plug IP Address",
                value=st.session_state.live_host,
                placeholder="e.g. 192.168.1.50",
            )
            st.session_state.live_host = host
        with col_user:
            tp_email = st.text_input("TP-Link Account Email", placeholder="name@example.com")
        with col_pass:
            tp_password = st.text_input("TP-Link Password", type="password", placeholder="Required for Tapo P110")
        with col_int:
            poll_interval = st.number_input("Poll every (sec)", min_value=2, max_value=30, value=3, step=1)

        scan_col, tip_col = st.columns([1.2, 3])
        with scan_col:
            if st.button("Scan Wi-Fi for Tapo plugs", use_container_width=True):
                with st.spinner("Scanning local Wi-Fi for Tapo smart plugs..."):
                    scan = discover_tapo_devices(tp_email, tp_password)
                if scan["ok"]:
                    st.session_state.discovered_devices = scan["devices"]
                    if scan["devices"]:
                        st.session_state.live_host = scan["devices"][0]["host"]
                        st.success(f"Found {len(scan['devices'])} device(s). Auto-filled IP: {st.session_state.live_host}")
                    else:
                        st.warning("No Tapo devices replied on this Wi-Fi. Check that laptop and plug share the same network.")
                else:
                    st.error(scan.get("error", "Scan failed."))
        with tip_col:
            st.caption(
                "Tip: Credentials stay only in temporary memory and are never saved to disk. "
                "Enable 'Third-Party Compatibility' inside the Tapo phone app before connecting."
            )

        if st.session_state.discovered_devices:
            st.dataframe(pd.DataFrame(st.session_state.discovered_devices), use_container_width=True, hide_index=True)

    # Control buttons
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        read_once = st.button("Read once", use_container_width=True)
    with b2:
        start_live = st.button("Start live monitoring", type="primary", use_container_width=True, disabled=st.session_state.live_polling)
    with b3:
        stop_live = st.button("Stop live monitoring", use_container_width=True, disabled=not st.session_state.live_polling)
    with b4:
        clear_live = st.button("Clear live session", use_container_width=True)

    if clear_live:
        st.session_state.live_polling = False
        st.session_state.live_history = []
        st.session_state.live_last_meta = None
        st.session_state.live_last_error = None
        st.session_state.locked_baseline_w = None
        st.session_state.locked_baseline_scale = None
        st.session_state.live_status = "Live session cleared. Waiting for physical device readings."

    if stop_live:
        st.session_state.live_polling = False
        st.session_state.live_status = "Live polling paused by user."

    if start_live:
        if not st.session_state.live_host.strip():
            st.warning("Enter the Tapo P110 IP address (or click 'Scan Wi-Fi for Tapo plugs') first.")
        else:
            st.session_state.live_polling = True
            st.session_state.live_last_error = None

    should_poll_now = read_once or st.session_state.live_polling
    if should_poll_now:
        if not st.session_state.live_host.strip():
            st.warning("Enter the Tapo P110 IP address first.")
            st.session_state.live_polling = False
        else:
            with st.spinner("Reading live power from Tapo P110..."):
                reading = get_tapo_reading(st.session_state.live_host.strip(), tp_email, tp_password)
            if reading.get("ok"):
                record = build_live_record(reading, st.session_state.live_history)
                st.session_state.live_history.append(record)
                # Keep last 200 readings so the chart stays responsive
                if len(st.session_state.live_history) > 200:
                    st.session_state.live_history = st.session_state.live_history[-200:]
                st.session_state.live_last_meta = reading
                st.session_state.live_last_error = None
                st.session_state.live_status = (
                    f"Connected to {reading.get('device_name', 'Tapo Plug')} ({reading.get('model', 'P110')}) • "
                    f"Last real reading at {record['timestamp'].strftime('%H:%M:%S')}"
                )
            else:
                st.session_state.live_last_error = reading.get("error", "Could not read the device.")
                st.session_state.live_status = "Connection failed — live polling stopped."
                st.session_state.live_polling = False

    if st.session_state.live_last_error:
        st.error(st.session_state.live_last_error)

    st.markdown(f"**Live status:** {st.session_state.live_status}")

    if st.session_state.live_history:
        live_df = pd.DataFrame(st.session_state.live_history)
        ai_result = analyze_anomalies(
            live_df,
            locked_baseline_w=st.session_state.locked_baseline_w,
            locked_scale=st.session_state.locked_baseline_scale,
        )
        live_df["AI status"] = ai_result["statuses"]
        live_df["AI explanation"] = ai_result["reasons"]

        security = verify_reading_stream(live_df)
        sec_rows = set()
        for ev in security["events"]:
            sec_rows.update(ev.get("affected_rows", []))
        live_df["Security flag"] = ["Flagged" if i in sec_rows else "OK" for i in range(len(live_df))]

        # Baseline calibration strip (Lock / Unlock Baseline)
        cal_info, cal_btn = st.columns([3.2, 1])
        with cal_info:
            if st.session_state.locked_baseline_w is not None:
                st.success(
                    f"Baseline locked at **{st.session_state.locked_baseline_w:.1f} W**. "
                    "Sustained power spikes will stay flagged until you unlock."
                )
            elif ai_result["baseline_w"] is not None:
                st.info(
                    f"Auto-learned baseline: **~{ai_result['baseline_w']:.1f} W**. "
                    "Click **Lock baseline** once idle power is steady, then trigger a heavy load."
                )
            else:
                st.caption(
                    f"Baseline calibration: Collecting initial steady readings ({len(live_df)}/10) "
                    "before Lock Baseline becomes available."
                )
        with cal_btn:
            if st.session_state.locked_baseline_w is not None:
                st.button(
                    "Unlock baseline",
                    on_click=unlock_baseline_callback,
                    use_container_width=True,
                )
            elif ai_result["baseline_w"] is not None:
                st.button(
                    "Lock baseline",
                    type="primary",
                    on_click=lock_baseline_callback,
                    args=(ai_result["baseline_w"], ai_result["baseline_scale"]),
                    use_container_width=True,
                )
            else:
                st.button("Lock baseline", disabled=True, use_container_width=True)

        meta = st.session_state.live_last_meta or {}
        latest_power = live_df["power_w"].iloc[-1]
        today_kwh = meta.get("energy_today_kwh")
        today_str = f"{today_kwh:.3f} kWh" if today_kwh is not None else "N/A"
        baseline_label = "Locked Baseline" if ai_result.get("baseline_locked") else "Learned Baseline"
        baseline_str = (
            f"{ai_result['baseline_w']:.1f} W"
            if ai_result["baseline_w"] is not None
            else f"Learning ({len(live_df)}/10)"
        )
        anomaly_count = int((live_df["AI status"] == "Anomaly").sum())
        sec_count = len(security["events"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Live Power", f"{latest_power:.1f} W")
        m2.metric(baseline_label, baseline_str)
        m3.metric("Plug Energy Today", today_str)
        m4.metric("Live AI Anomalies", anomaly_count)
        m5.metric("Stream Security", f"{sec_count} alert(s)" if sec_count else "Verified")

        if meta.get("voltage_v") is not None or meta.get("current_a") is not None:
            extras = []
            if meta.get("voltage_v") is not None:
                extras.append(f"Voltage: **{meta['voltage_v']:.1f} V**")
            if meta.get("current_a") is not None:
                extras.append(f"Current: **{meta['current_a']:.3f} A**")
            st.caption("Additional hardware telemetry reported by plug: " + " | ".join(extras))

        chart = build_power_chart(
            live_df,
            ai_result,
            title=f"Live Hardware Power Stream — {meta.get('device_name', 'Tapo Plug')}",
            time_format="%H:%M:%S",
        )
        st.plotly_chart(chart, use_container_width=True)

        render_analysis_panels(live_df, ai_result, security)

        log_header, dl_col = st.columns([3, 1])
        with log_header:
            st.markdown("#### Live Hardware Reading Log (SHA-256 Signed)")
        with dl_col:
            csv_bytes = live_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download live CSV",
                data=csv_bytes,
                file_name=f"secure_watt_live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(
            live_df[["sequence", "timestamp", "power_w", "energy_kwh", "signature", "AI status", "Security flag", "AI explanation"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        cal_info, cal_btn = st.columns([3.2, 1])
        with cal_info:
            st.caption(
                "Baseline calibration: Once your Tapo P110 connects and records 10 steady readings, "
                "click **Lock baseline** to freeze normal power before triggering a heavy laptop workload."
            )
        with cal_btn:
            st.button("Lock baseline", disabled=True, use_container_width=True)

    # Trigger next poll cycle automatically when continuous live monitoring is active
    if st.session_state.live_polling:
        time.sleep(int(poll_interval))
        st.rerun()

# ==============================================================================
# MODE 2: SIMULATION LAB (CONTROLLED TEST SCENARIOS)
# ==============================================================================
else:
    st.subheader("Simulation Lab (Controlled Test Scenarios)")
    st.warning(
        "SIMULATION MODE — All readings below are generated test data modelling a 120 W laptop charger. "
        "They are clearly labelled synthetic scenarios, not real measurements from a physical appliance."
    )

    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl1:
        selected = st.selectbox(
            "Choose a test scenario",
            SCENARIOS,
            index=SCENARIOS.index(st.session_state.sim_scenario),
        )
    with ctrl2:
        st.write("")
        st.write("")
        regenerate = st.button("Generate fresh test run", type="primary", use_container_width=True)

    if selected != st.session_state.sim_scenario:
        st.session_state.sim_scenario = selected
        st.session_state.demo_df = inject_scenario(
            make_demo_data(seed=st.session_state.sim_seed),
            selected,
        )
    elif regenerate:
        st.session_state.sim_seed += 1
        st.session_state.demo_df = inject_scenario(
            make_demo_data(seed=st.session_state.sim_seed),
            st.session_state.sim_scenario,
        )

    df = st.session_state.demo_df.copy().reset_index(drop=True)

    ai_result = analyze_anomalies(df)
    df["AI status"] = ai_result["statuses"]
    df["AI explanation"] = ai_result["reasons"]

    security = verify_reading_stream(df)
    sec_rows = set()
    for ev in security["events"]:
        sec_rows.update(ev.get("affected_rows", []))
    df["Security flag"] = ["Flagged" if i in sec_rows else "OK" for i in range(len(df))]

    latest_val = df["power_w"].iloc[-1]
    latest_power_str = "Missing" if pd.isna(latest_val) else f"{latest_val:.1f} W"
    baseline_str = f"{ai_result['baseline_w']:.1f} W" if ai_result["baseline_w"] is not None else "Collecting..."
    anomaly_count = int((df["AI status"] == "Anomaly").sum())
    sec_alert_count = len(security["events"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest Power", latest_power_str)
    m2.metric("Learned Baseline", baseline_str)
    m3.metric("AI Flagged Readings", anomaly_count)
    m4.metric("Cybersecurity Alerts", f"{sec_alert_count} active" if sec_alert_count else "Secure")

    fig = build_power_chart(
        df,
        ai_result,
        title=f"Simulated Power Stream — Scenario: {st.session_state.sim_scenario}",
        time_format="%H:%M",
    )
    st.plotly_chart(fig, use_container_width=True)

    render_analysis_panels(df, ai_result, security)

    st.markdown("#### Full Reading Log & SHA-256 Signatures")
    st.dataframe(
        df[["sequence", "timestamp", "power_w", "energy_kwh", "signature", "AI status", "Security flag", "AI explanation"]],
        use_container_width=True,
        hide_index=True,
    )

st.divider()
st.caption("Secure Watt • DSCE IDT Prototype • Live measurements and simulated test data are strictly separated.")
