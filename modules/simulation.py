import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from modules.detectors import compute_reading_signature

SCENARIOS = [
    "Normal operation",
    "Unusual power spike",
    "Gradual power increase",
    "Replay old readings",
    "Tampered readings",
    "Missing readings",
    "Duplicate readings",
]


def _recalculate_energy_and_sign(df):
    """Recalculate cumulative kWh from power_w and attach genuine SHA-256 signatures."""
    df = df.copy()
    valid_power = df["power_w"].fillna(0.0)
    df["energy_kwh"] = np.round(np.cumsum(valid_power / 60000.0), 6)
    df["signature"] = [
        compute_reading_signature(
            df["sequence"].iloc[i],
            df["timestamp"].iloc[i],
            df["power_w"].iloc[i],
            df["energy_kwh"].iloc[i],
        )
        for i in range(len(df))
    ]
    return df


def make_demo_data(n=50, seed=12):
    """
    Generate realistic simulated readings for a 120W laptop charger
    during normal steady usage (~48 W average draw).
    """
    rng = np.random.default_rng(seed)
    start = datetime.now().replace(second=0, microsecond=0) - timedelta(minutes=n - 1)
    power = np.round(np.clip(rng.normal(48.0, 2.2, n), 41.0, 55.0), 2)
    timestamps = [start + timedelta(minutes=i) for i in range(n)]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "power_w": power,
        "energy_kwh": 0.0,
        "sequence": list(range(1, n + 1)),
        "source": ["SIMULATED"] * n,
    })
    return _recalculate_energy_and_sign(df)


def inject_scenario(df, scenario):
    """Inject a controlled electrical anomaly or cybersecurity attack into test data."""
    df = df.copy().reset_index(drop=True)

    if scenario == "Normal operation":
        return df

    elif scenario == "Unusual power spike":
        # Genuine sudden load spike (e.g., heavy workload / fault): energy & signatures stay valid
        df.loc[df.index[-2], "power_w"] = 112.0
        df.loc[df.index[-1], "power_w"] = 106.5
        return _recalculate_energy_and_sign(df)

    elif scenario == "Gradual power increase":
        # Genuine sustained ramp-up over 12 minutes: energy & signatures stay valid
        df.loc[df.index[-12:], "power_w"] = np.round(np.linspace(52.0, 98.0, 12), 2)
        return _recalculate_energy_and_sign(df)

    elif scenario == "Replay old readings":
        # Attacker re-sends an old 5-minute block of genuine readings at the end of the stream
        replayed_block = df.iloc[10:15].copy()
        df = pd.concat([df.iloc[:-5], replayed_block], ignore_index=True)
        return df

    elif scenario == "Tampered readings":
        # Attacker alters power_w in transit without updating energy_kwh or knowing the signing key
        tamper_idx = df.index[-2]
        df.loc[tamper_idx, "power_w"] = 135.0
        return df

    elif scenario == "Missing readings":
        # Network drop loses 3 consecutive packets (seq 42, 43, 44) + 1 empty sensor value
        df = df.drop(index=[41, 42, 43]).reset_index(drop=True)
        missing_idx = df.index[-4]
        df.loc[missing_idx, "power_w"] = np.nan
        df.loc[missing_idx, "signature"] = compute_reading_signature(
            df.loc[missing_idx, "sequence"],
            df.loc[missing_idx, "timestamp"],
            df.loc[missing_idx, "power_w"],
            df.loc[missing_idx, "energy_kwh"],
        )
        return df

    elif scenario == "Duplicate readings":
        # Same packet is transmitted 3 times back-to-back
        duplicate_row = df.iloc[[-3]].copy()
        df = pd.concat([df.iloc[:-2], duplicate_row, duplicate_row], ignore_index=True)
        return df

    return df
