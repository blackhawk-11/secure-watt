import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Shared key used to generate a tamper-evident SHA-256 fingerprint for each reading
GATEWAY_SECRET = "SECURE_WATT_GATEWAY_V1"


def compute_reading_signature(sequence, timestamp, power_w, energy_kwh):
    """Create a short SHA-256 digital fingerprint for a single power reading."""
    ts_str = pd.Timestamp(timestamp).strftime("%Y-%m-%dT%H:%M:%S")
    power_str = "MISSING" if pd.isna(power_w) else f"{float(power_w):.2f}"
    energy_str = "MISSING" if pd.isna(energy_kwh) else f"{float(energy_kwh):.6f}"
    payload = f"{GATEWAY_SECRET}|{int(sequence)}|{ts_str}|{power_str}|{energy_str}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def analyze_anomalies(df, locked_baseline_w=None, locked_scale=None):
    """
    Hybrid AI anomaly detector:
    Uses Isolation Forest (machine learning) combined with a robust baseline
    guardrail. Supports an optional locked baseline for stable live demos.
    """
    n = len(df)
    statuses = ["Normal"] * n
    reasons = ["Within normal operating range."] * n
    is_locked = locked_baseline_w is not None

    power_series = pd.to_numeric(df["power_w"], errors="coerce")
    valid_indices = [i for i, val in enumerate(power_series) if pd.notna(val)]

    for i in range(n):
        if pd.isna(power_series.iloc[i]):
            statuses[i] = "Missing"
            reasons[i] = "Power value missing (handled by data integrity check)."

    if len(valid_indices) < 10 and not is_locked:
        for i in valid_indices:
            statuses[i] = "Insufficient data"
            reasons[i] = "Collecting baseline readings (need at least 10 valid points)."
        return {
            "statuses": statuses,
            "reasons": reasons,
            "baseline_w": None,
            "baseline_scale": None,
            "baseline_locked": False,
            "model_used": "Collecting baseline",
        }

    if len(valid_indices) == 0:
        return {
            "statuses": statuses,
            "reasons": reasons,
            "baseline_w": round(float(locked_baseline_w), 1) if is_locked else None,
            "baseline_scale": round(float(locked_scale), 2) if locked_scale is not None else None,
            "baseline_locked": is_locked,
            "model_used": "Locked Baseline Guardrail" if is_locked else "Collecting baseline",
        }

    valid_values = power_series.iloc[valid_indices].to_numpy(dtype=float)

    if is_locked:
        baseline_median = float(locked_baseline_w)
        scale = max(float(locked_scale), 2.5) if locked_scale is not None else 2.5
    else:
        # Use the initial 60% of valid readings as the reference baseline
        baseline_count = max(10, int(len(valid_values) * 0.6))
        baseline_slice = valid_values[:baseline_count]
        baseline_median = float(np.median(baseline_slice))
        baseline_mad = float(np.median(np.abs(baseline_slice - baseline_median)))
        scale = max(1.4826 * baseline_mad, 2.5)

    # Build features for Isolation Forest: raw power, baseline offset, sudden jump, rolling drift
    deltas = np.diff(valid_values, prepend=valid_values[0])
    rolling_mean = pd.Series(valid_values).rolling(window=5, min_periods=1).mean().to_numpy()

    if len(valid_values) >= 10:
        features = np.column_stack([
            valid_values,
            valid_values - baseline_median,
            deltas,
            rolling_mean - baseline_median,
        ])
        model = IsolationForest(n_estimators=100, contamination=0.08, random_state=42)
        predictions = model.fit_predict(features)  # -1 means anomalous, 1 means normal
    else:
        predictions = np.ones(len(valid_values), dtype=int)

    ml_deviation_guard = max(3.2 * scale, 12.0)
    strong_deviation_guard = max(3.5 * scale, 14.0) if is_locked else max(4.5 * scale, 18.0)
    baseline_label = f"locked baseline of {baseline_median:.1f} W" if is_locked else f"normal baseline of ~{baseline_median:.1f} W"

    for pos, row_idx in enumerate(valid_indices):
        val = valid_values[pos]
        dev = val - baseline_median
        delta = deltas[pos]

        is_ml_anomaly = (predictions[pos] == -1) and (abs(dev) > ml_deviation_guard)
        is_strong_outlier = abs(dev) > strong_deviation_guard

        if is_ml_anomaly or is_strong_outlier:
            statuses[row_idx] = "Anomaly"
            if abs(delta) >= 20.0:
                reasons[row_idx] = (
                    f"Sudden power spike/drop: {val:.1f} W "
                    f"(jumped {delta:+.1f} W; {baseline_label})."
                )
            elif dev > 0:
                reasons[row_idx] = (
                    f"Elevated power draw: {val:.1f} W "
                    f"({dev:+.1f} W above {baseline_label})."
                )
            else:
                reasons[row_idx] = (
                    f"Unusual power drop: {val:.1f} W "
                    f"({dev:+.1f} W below {baseline_label})."
                )

    return {
        "statuses": statuses,
        "reasons": reasons,
        "baseline_w": round(baseline_median, 1),
        "baseline_scale": round(scale, 2),
        "baseline_locked": is_locked,
        "model_used": (
            "Isolation Forest (ML) + Locked Baseline Guardrail"
            if is_locked
            else "Isolation Forest (ML) + Statistical Guardrail"
        ),
    }


def detect_anomalies(df):
    """Return a list of status labels (keeps full compatibility with older callers)."""
    return analyze_anomalies(df)["statuses"]


def verify_reading_stream(df, scenario=None):
    """
    Inspect the reading stream purely from the data itself (ignores scenario name).
    Checks for: Replay attacks, Duplicate packets, Missing packets/values,
    SHA-256 signature tampering, and Power-vs-Energy physics mismatches.
    """
    _ = scenario  # Explicitly unused; kept only so older callers do not crash.
    events = []

    if df is None or len(df) == 0:
        return {"issues": [], "events": [], "status": "Secure"}

    work = df.reset_index(drop=True)
    timestamps = pd.to_datetime(work["timestamp"])
    has_seq = "sequence" in work.columns
    has_sig = "signature" in work.columns
    has_energy = "energy_kwh" in work.columns

    # 1. Replay attack detection (timestamps or sequence numbers move backwards)
    replay_rows = []
    for i in range(1, len(work)):
        time_went_back = timestamps.iloc[i] < timestamps.iloc[i - 1]
        seq_went_back = has_seq and (work["sequence"].iloc[i] < work["sequence"].iloc[i - 1])
        if time_went_back or seq_went_back:
            replay_rows.append(i)

    if replay_rows:
        events.append({
            "type": "Replay Attack",
            "severity": "High",
            "title": "Replay attack detected",
            "details": (
                f"Older historical readings were re-injected out of order "
                f"(timestamp/sequence jumped backwards at row(s) {replay_rows})."
            ),
            "affected_rows": replay_rows,
        })

    # 2. Duplicate packet detection (exact same timestamp & sequence repeated back-to-back)
    duplicate_rows = []
    for i in range(1, len(work)):
        same_time = timestamps.iloc[i] == timestamps.iloc[i - 1]
        same_seq = has_seq and (work["sequence"].iloc[i] == work["sequence"].iloc[i - 1])
        if same_time and (same_seq or not has_seq):
            duplicate_rows.append(i)

    if duplicate_rows:
        events.append({
            "type": "Duplicate Readings",
            "severity": "Medium",
            "title": "Duplicate reading transmission detected",
            "details": (
                f"{len(duplicate_rows)} reading(s) repeated the exact same timestamp and "
                f"sequence number back-to-back (row(s) {duplicate_rows})."
            ),
            "affected_rows": duplicate_rows,
        })

    # 3. Dropped / missing packets (sequence number jumps by more than 1)
    gap_rows = []
    missing_packet_count = 0
    if has_seq:
        for i in range(1, len(work)):
            seq_diff = int(work["sequence"].iloc[i] - work["sequence"].iloc[i - 1])
            if seq_diff > 1:
                gap_rows.append(i)
                missing_packet_count += (seq_diff - 1)

    if gap_rows:
        events.append({
            "type": "Missing Packets",
            "severity": "Medium",
            "title": "Dropped readings detected in stream",
            "details": (
                f"{missing_packet_count} expected packet(s) never arrived "
                f"(sequence gap found before row(s) {gap_rows})."
            ),
            "affected_rows": gap_rows,
        })

    # 4. Missing sensor values (NaN in power_w)
    nan_rows = [i for i, val in enumerate(work["power_w"]) if pd.isna(val)]
    if nan_rows:
        events.append({
            "type": "Missing Sensor Value",
            "severity": "Medium",
            "title": "Empty sensor reading detected",
            "details": f"{len(nan_rows)} reading(s) arrived with no power value (row(s) {nan_rows}).",
            "affected_rows": nan_rows,
        })

    # 5. Cryptographic integrity check (SHA-256 signature verification)
    tampered_sig_rows = []
    if has_sig and has_seq and has_energy:
        for i in range(len(work)):
            expected_sig = compute_reading_signature(
                work["sequence"].iloc[i],
                work["timestamp"].iloc[i],
                work["power_w"].iloc[i],
                work["energy_kwh"].iloc[i],
            )
            if str(work["signature"].iloc[i]) != expected_sig:
                tampered_sig_rows.append(i)

    if tampered_sig_rows:
        events.append({
            "type": "Tampered Readings",
            "severity": "Critical",
            "title": "Cryptographic tampering detected (SHA-256 mismatch)",
            "details": (
                f"{len(tampered_sig_rows)} reading(s) failed digital signature verification, "
                f"proving the data was modified after measurement (row(s) {tampered_sig_rows})."
            ),
            "affected_rows": tampered_sig_rows,
        })

    # 6. Physics consistency check (does reported power match cumulative energy change?)
    physics_mismatch_rows = []
    if has_energy:
        for i in range(1, len(work)):
            seq_ok = (not has_seq) or (int(work["sequence"].iloc[i] - work["sequence"].iloc[i - 1]) == 1)
            dt_minutes = (timestamps.iloc[i] - timestamps.iloc[i - 1]).total_seconds() / 60.0
            p_curr = work["power_w"].iloc[i]
            e_curr = work["energy_kwh"].iloc[i]
            e_prev = work["energy_kwh"].iloc[i - 1]

            if seq_ok and dt_minutes > 0 and pd.notna(p_curr) and pd.notna(e_curr) and pd.notna(e_prev):
                expected_dkwh = float(p_curr) * (dt_minutes / 60000.0)
                actual_dkwh = float(e_curr) - float(e_prev)
                tolerance = max(0.0005, 0.35 * expected_dkwh)
                if actual_dkwh < -1e-6 or abs(actual_dkwh - expected_dkwh) > tolerance:
                    physics_mismatch_rows.append(i)

    if physics_mismatch_rows:
        events.append({
            "type": "Physics Mismatch",
            "severity": "High",
            "title": "Power vs. energy inconsistency detected",
            "details": (
                f"Reported wattage does not match cumulative energy consumption at "
                f"row(s) {physics_mismatch_rows}, indicating altered telemetry."
            ),
            "affected_rows": physics_mismatch_rows,
        })

    issues = [f"{e['title']}: {e['details']}" for e in events]
    return {
        "issues": issues,
        "events": events,
        "status": "Alert" if events else "Secure",
    }


if __name__ == "__main__":
    # Built-in self-test to verify all 7 scenarios + Locked Baseline endurance test
    from modules.simulation import SCENARIOS, make_demo_data, inject_scenario

    print("\n=== SECURE WATT: ENGINE SELF-TEST ===\n")
    for name in SCENARIOS:
        test_df = inject_scenario(make_demo_data(), name)
        ai = analyze_anomalies(test_df)
        sec = verify_reading_stream(test_df)
        anomaly_count = sum(1 for s in ai["statuses"] if s == "Anomaly")
        missing_count = sum(1 for s in ai["statuses"] if s == "Missing")
        sec_types = [e["type"] for e in sec["events"]] or ["None"]
        print(
            f"Scenario: {name:<24} | AI Anomalies: {anomaly_count:<2} "
            f"(Missing: {missing_count}) | Security: {', '.join(sec_types)}"
        )

    # Verify Locked Baseline stays reliable during a long sustained spike (10 idle + 25 heavy load)
    endurance_df = pd.DataFrame({"power_w": [25.0] * 10 + [95.0] * 25})
    locked_ai = analyze_anomalies(endurance_df, locked_baseline_w=25.0, locked_scale=2.5)
    locked_flags = sum(1 for s in locked_ai["statuses"] if s == "Anomaly")
    print(f"\nLocked Baseline Endurance Test   | Flagged: {locked_flags}/25 sustained spike readings (Expected: 25/25)")
    print("\nSelf-test finished.\n")
