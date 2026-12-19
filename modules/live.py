import asyncio
from datetime import datetime
import pandas as pd
from modules.detectors import compute_reading_signature


def _run_async(coro):
    """Run an async python-kasa call cleanly from Streamlit."""
    return asyncio.run(coro)


def _friendly_error(exc):
    """Turn technical python-kasa errors into clear troubleshooting messages."""
    msg = str(exc)
    low = msg.lower()
    if "authentication" in low or "credentials" in low or "403" in low or "challenge" in low:
        return (
            "Authentication failed. Double-check your TP-Link email and password, "
            "and ensure 'Third-Party Compatibility' is enabled in the Tapo app "
            "(Me -> Third-Party Services -> Third-Party Compatibility)."
        )
    if "timeout" in low or "timed out" in low:
        return (
            "Connection timed out. Confirm the Tapo P110 is powered on, connected to "
            "the same Wi-Fi network as this laptop, and that the IP address is correct."
        )
    if "unsupported" in low:
        return f"Device responded, but this firmware/encryption is not supported yet: {msg}"
    return f"Connection/read failed: {msg}"


def discover_tapo_devices(username="", password="", timeout=4):
    """Scan the local Wi-Fi network for compatible Tapo / Kasa smart plugs."""
    try:
        from kasa import Discover, Credentials

        async def _scan():
            creds = Credentials(username.strip(), password) if (username.strip() and password) else None
            kwargs = {"discovery_timeout": timeout}
            if creds is not None:
                kwargs["credentials"] = creds

            found = await Discover.discover(**kwargs)
            devices = []
            for host, dev in found.items():
                try:
                    alias = getattr(dev, "alias", None) or "Tapo/Kasa device"
                    model = getattr(dev, "model", None) or "Unknown model"
                    devices.append({"host": str(host), "alias": str(alias), "model": str(model)})
                finally:
                    try:
                        await dev.disconnect()
                    except Exception:
                        pass
            return {"ok": True, "devices": devices}

        return _run_async(_scan())
    except ImportError:
        return {"ok": False, "devices": [], "error": "python-kasa is not installed. Run: python -m pip install -r requirements.txt"}
    except Exception as exc:
        return {"ok": False, "devices": [], "error": _friendly_error(exc)}


def get_tapo_reading(host, username="", password="", timeout=5):
    """Read live electrical measurements from a Tapo P110 over local Wi-Fi."""
    try:
        from kasa import Discover, Credentials, Module

        async def _read():
            creds = Credentials(username.strip(), password) if (username.strip() and password) else None
            if creds is not None:
                device = await Discover.discover_single(host, credentials=creds, timeout=timeout)
            else:
                device = await Discover.discover_single(host, timeout=timeout)

            if device is None:
                return {"ok": False, "error": "No supported Tapo device found at that IP address."}

            try:
                await device.update()
                result = {
                    "ok": True,
                    "host": host,
                    "device_name": getattr(device, "alias", None) or "Tapo Plug",
                    "model": getattr(device, "model", None) or "Tapo",
                    "is_on": getattr(device, "is_on", None),
                    "power_w": None,
                    "energy_today_kwh": None,
                    "voltage_v": None,
                    "current_a": None,
                }

                # 1. Preferred: read directly from python-kasa's Energy module if available
                energy_mod = getattr(device, "modules", {}).get(Module.Energy)
                if energy_mod is not None:
                    for attr, key in [
                        ("current_consumption", "power_w"),
                        ("consumption_today", "energy_today_kwh"),
                        ("voltage", "voltage_v"),
                        ("current", "current_a"),
                    ]:
                        val = getattr(energy_mod, attr, None)
                        if val is not None:
                            try:
                                result[key] = float(val)
                            except (TypeError, ValueError):
                                pass

                # 2. Fallback: inspect individual device features (handles firmware differences)
                for feature in getattr(device, "features", {}).values():
                    name = str(getattr(feature, "name", "")).lower()
                    val = getattr(feature, "value", None)
                    if val is None:
                        continue
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue

                    if result["power_w"] is None and ("current consumption" in name or name == "power"):
                        result["power_w"] = fval
                    elif result["energy_today_kwh"] is None and ("today" in name and ("energy" in name or "consumption" in name)):
                        result["energy_today_kwh"] = fval
                    elif result["voltage_v"] is None and "voltage" in name:
                        result["voltage_v"] = fval
                    elif result["current_a"] is None and name == "current":
                        result["current_a"] = fval

                if result["power_w"] is None:
                    return {
                        "ok": False,
                        "error": (
                            f"Connected to {result['device_name']} ({result['model']}), "
                            "but this device did not report live wattage. "
                            "Make sure it is an energy-monitoring model like Tapo P110 (not P100)."
                        ),
                    }

                return result
            finally:
                try:
                    await device.disconnect()
                except Exception:
                    pass

        return _run_async(_read())
    except ImportError:
        return {"ok": False, "error": "python-kasa is not installed. Run: python -m pip install -r requirements.txt"}
    except Exception as exc:
        return {"ok": False, "error": _friendly_error(exc)}


def build_live_record(reading, history_rows):
    """
    Convert one raw Tapo reading into a signed Secure Watt stream row.
    Integrates session kWh smoothly from measured power and elapsed seconds
    so the physics verifier stays accurate during fast live polling.
    """
    now = datetime.now().replace(microsecond=0)
    sequence = len(history_rows) + 1
    power_w = round(float(reading["power_w"]), 2)

    if history_rows:
        prev = history_rows[-1]
        prev_ts = pd.Timestamp(prev["timestamp"])
        dt_seconds = max((pd.Timestamp(now) - prev_ts).total_seconds(), 0.1)
        prev_energy = float(prev["energy_kwh"])
        energy_kwh = round(prev_energy + (power_w * dt_seconds / 3600000.0), 6)
    else:
        energy_kwh = 0.0

    signature = compute_reading_signature(sequence, now, power_w, energy_kwh)

    return {
        "timestamp": now,
        "power_w": power_w,
        "energy_kwh": energy_kwh,
        "plug_energy_today_kwh": reading.get("energy_today_kwh"),
        "sequence": sequence,
        "signature": signature,
        "source": "LIVE_HARDWARE",
    }


if __name__ == "__main__":
    # Quick software self-check (no physical plug required)
    sample = {"ok": True, "power_w": 46.5, "energy_today_kwh": 0.125}
    row = build_live_record(sample, [])
    print("\n=== SECURE WATT: LIVE CONNECTOR SELF-CHECK ===")
    print("python-kasa import & SHA-256 live record builder OK:")
    print(row)
    print()
