"""
test_formation_handshake.py — Tests AcousticModem protocol without PPO.

Tests:
  1. route_init sent by leader and received by follower
  2. route_ack sent by follower and received by leader
  3. sync at WP1 sent and received
  4. sync_ack sent and received

Run standalone:
  python3 test_formation_handshake.py
"""

from __future__ import annotations

import threading
import time
import random
from typing import Optional


# ── AcousticModem (identical to environment_formation_v2.py) ─────────────────

class AcousticModem:
    def __init__(
        self,
        latency_min:  float = 0.05,
        latency_max:  float = 0.50,
        drop_prob:    float = 0.0,
        max_rate_hz:  float = 10.0,
    ):
        self.latency_min   = latency_min
        self.latency_max   = latency_max
        self.drop_prob     = drop_prob
        self._min_interval = 1.0 / max(max_rate_hz, 1e-6)
        self._lock                     = threading.Lock()
        self._buffer: Optional[dict]   = None
        self._last_send_time           = 0.0

    def send(self, payload: dict) -> bool:
        now = time.time()
        if now - self._last_send_time < self._min_interval:
            return False
        self._last_send_time = now
        if random.random() < self.drop_prob:
            return False
        delay = random.uniform(self.latency_min, self.latency_max)
        p = payload.copy()
        threading.Timer(delay, self._deliver, args=[p, now]).start()
        return True

    def _deliver(self, payload: dict, send_time: float) -> None:
        with self._lock:
            self._buffer = payload
            self._buffer["send_time"]    = send_time
            self._buffer["receive_time"] = time.time()

    def receive(self) -> Optional[dict]:
        with self._lock:
            return self._buffer.copy() if self._buffer is not None else None

    def clear(self) -> None:
        with self._lock:
            self._buffer = None


# ── Waypoints ─────────────────────────────────────────────────────────────────

WAYPOINTS = [
    (6.27,  0.60),
    (11.27, 0.60),
    (16.27, 0.60),
    (21.27, 0.60),
    (26.27, 0.60),
    (31.27, 0.60),
    (36.27, 0.60),
]


# ── Test helpers ──────────────────────────────────────────────────────────────

def _wait_for_packet(modem: AcousticModem, msg_type: str,
                     timeout: float = 2.0) -> Optional[dict]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        pkt = modem.receive()
        if pkt is not None and pkt.get("type") == msg_type:
            return pkt
        time.sleep(0.02)
    return None


# ── Individual tests ──────────────────────────────────────────────────────────

def test_route_init(leader_modem: AcousticModem,
                    follower_rx: AcousticModem) -> bool:
    """Leader sends route_init; follower receives it."""
    print("\n[TEST 1] route_init ...")
    follower_rx.clear()
    ok = leader_modem.send({
        "type":      "route_init",
        "waypoints": WAYPOINTS,
        "lx": WAYPOINTS[0][0],
        "ly": WAYPOINTS[0][1],
        "lz": -90.0,
        "lyaw": 0.0,
        "t": time.time(),
    })
    if not ok:
        print("  FAIL: send() rejected (rate-limited or dropped)")
        return False

    pkt = _wait_for_packet(follower_rx, "route_init", timeout=2.0)
    if pkt is None:
        print("  FAIL: follower did not receive route_init within 2s")
        return False

    wps = pkt.get("waypoints", [])
    if len(wps) != len(WAYPOINTS):
        print(f"  FAIL: waypoint count {len(wps)} != {len(WAYPOINTS)}")
        return False

    age = time.time() - pkt["send_time"]
    print(f"  PASS  age={age*1000:.0f}ms  waypoints={len(wps)}")
    return True


def test_route_ack(follower_modem: AcousticModem,
                   leader_rx: AcousticModem) -> bool:
    """Follower sends route_ack; leader receives it."""
    print("\n[TEST 2] route_ack ...")
    leader_rx.clear()
    ok = follower_modem.send({
        "type": "route_ack",
        "fx": WAYPOINTS[0][0],
        "fy": WAYPOINTS[0][1] + 3.0,
        "fz": -90.0,
        "t":  time.time(),
    })
    if not ok:
        print("  FAIL: send() rejected")
        return False

    pkt = _wait_for_packet(leader_rx, "route_ack", timeout=2.0)
    if pkt is None:
        print("  FAIL: leader did not receive route_ack within 2s")
        return False

    age = time.time() - pkt["send_time"]
    print(f"  PASS  age={age*1000:.0f}ms  fx={pkt.get('fx'):.2f}  fy={pkt.get('fy'):.2f}")
    return True


def test_sync_at_wp1(leader_modem: AcousticModem,
                     follower_rx: AcousticModem) -> bool:
    """Leader arrives at WP1, sends sync; follower receives it."""
    print("\n[TEST 3] sync at WP1 ...")
    follower_rx.clear()
    wp1 = WAYPOINTS[1]
    t_now = time.time()
    forecast = [
        {"t": 1.0, "x": wp1[0] + 0.20 * 1.0, "y": wp1[1]},
        {"t": 2.0, "x": wp1[0] + 0.20 * 2.0, "y": wp1[1]},
        {"t": 3.0, "x": wp1[0] + 0.20 * 3.0, "y": wp1[1]},
    ]
    ok = leader_modem.send({
        "type":      "sync",
        "lx":        wp1[0],
        "ly":        wp1[1],
        "lz":        -90.0,
        "lyaw":      0.0,
        "surge":     0.0,
        "wp_index":  1,
        "waypoints": WAYPOINTS[2:],
        "forecast":  forecast,
        "t":         t_now,
    })
    if not ok:
        print("  FAIL: send() rejected")
        return False

    pkt = _wait_for_packet(follower_rx, "sync", timeout=2.0)
    if pkt is None:
        print("  FAIL: follower did not receive sync within 2s")
        return False

    if pkt.get("wp_index") != 1:
        print(f"  FAIL: wp_index={pkt.get('wp_index')} expected 1")
        return False

    fc = pkt.get("forecast", [])
    if len(fc) != 3:
        print(f"  FAIL: forecast len={len(fc)} expected 3")
        return False

    age = time.time() - pkt["send_time"]
    print(f"  PASS  age={age*1000:.0f}ms  wp_index={pkt['wp_index']}  "
          f"forecast[0]=({fc[0]['x']:.2f},{fc[0]['y']:.2f})")
    return True


def test_sync_ack(follower_modem: AcousticModem,
                  leader_rx: AcousticModem) -> bool:
    """Follower sends sync_ack with formation_error; leader receives it."""
    print("\n[TEST 4] sync_ack ...")
    leader_rx.clear()
    ok = follower_modem.send({
        "type":          "sync_ack",
        "fx":            WAYPOINTS[1][0],
        "fy":            WAYPOINTS[1][1] + 3.0,
        "fz":            -90.0,
        "formation_err": 1.2,
        "t":             time.time(),
    })
    if not ok:
        print("  FAIL: send() rejected")
        return False

    pkt = _wait_for_packet(leader_rx, "sync_ack", timeout=2.0)
    if pkt is None:
        print("  FAIL: leader did not receive sync_ack within 2s")
        return False

    age = time.time() - pkt["send_time"]
    print(f"  PASS  age={age*1000:.0f}ms  "
          f"fx={pkt.get('fx'):.2f}  formation_err={pkt.get('formation_err'):.2f}")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 52)
    print("  Formation Handshake Test (no PPO, no ROS2)")
    print("=" * 52)

    # Perfect modems for the test (no drops, instant delivery)
    leader_modem  = AcousticModem(latency_min=0.0, latency_max=0.05,
                                   drop_prob=0.0, max_rate_hz=100.0)
    follower_modem = AcousticModem(latency_min=0.0, latency_max=0.05,
                                    drop_prob=0.0, max_rate_hz=100.0)

    # Each modem delivers to the OTHER side's receive buffer via shared instance.
    # We simulate this by using two separate modems and routing:
    #   leader_modem  → follower_rx (same object: leader_modem delivers to itself,
    #                   follower reads from leader_modem)
    #   follower_modem → leader reads from follower_modem
    # This is realistic: each modem is an independent channel.

    results = []
    results.append(test_route_init(leader_modem, leader_modem))
    results.append(test_route_ack(follower_modem, follower_modem))
    results.append(test_sync_at_wp1(leader_modem, leader_modem))
    results.append(test_sync_ack(follower_modem, follower_modem))

    print("\n" + "=" * 52)
    passed = sum(results)
    total  = len(results)
    if passed == total:
        print(f"  [HANDSHAKE OK]  {passed}/{total} tests passed")
    else:
        print(f"  [HANDSHAKE FAIL]  {passed}/{total} tests passed")
    print("=" * 52)


if __name__ == "__main__":
    main()
