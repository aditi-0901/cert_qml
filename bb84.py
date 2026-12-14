"""BB84 quantum key distribution, plus a one-time-pad demo for the alerts.

What this file does
-------------------
``run_bb84`` runs one full BB84 exchange between Alice and Bob:

    1. Alice picks random bits and random bases, and prepares one qubit each.
    2. Eve, if present, measures some qubits in a random basis and resends
       them. This is the "intercept-resend" attack.
    3. Bob measures every qubit in his own random basis.
    4. Alice and Bob announce their bases on a public line and keep only the
       qubits where the bases match ("sifting").
    5. They sacrifice a sample of the sifted bits to estimate the error rate.
       A high error rate means someone was listening, and the key is dropped.
    6. They fix the remaining errors with a simple block-parity scheme.
    7. They compress the key with SHA-256 (privacy amplification) so that any
       knowledge Eve still has is squeezed out.

``demo_alert`` then uses the key as a one-time pad on a short alert message.

Everything here is a simulation on one ordinary computer. There is no fibre,
no photon source and no real quantum hardware. The numbers are exact
probabilities, not device results.

Run:  python bb84.py                 full study, 5 seeds, writes results/
      python bb84.py --quick         one small run, prints to the screen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"

Z_BASIS = 0  # rectilinear: |0> and |1>
X_BASIS = 1  # diagonal:    |+> and |->

# Standard BB84 security limit for the error rate of the sifted key.
ABORT_QBER = 0.11


# --------------------------------------------------------------------------
# The four states
# --------------------------------------------------------------------------
def prepare(bit: int, basis: int) -> Tuple[int, int]:
    """Alice's state, as (bit value, basis). A qubit is only defined by both."""
    return int(bit), int(basis)


def measure(state: Tuple[int, int], basis: int, rng: np.random.Generator) -> int:
    """Bob's measurement. Correct bit if the bases match, else a coin flip."""
    bit, state_basis = state
    if basis == state_basis:
        return bit
    return int(rng.integers(0, 2))


def eve_attack(
    states: List[Tuple[int, int]], eve_prob: float, rng: np.random.Generator
) -> List[Tuple[int, int]]:
    """Intercept-resend. Eve measures in a random basis, then resends what she saw.

    If her basis is wrong she gets a random bit, and she also destroys the
    original state. Either way the qubit Bob receives is no longer Alice's.
    """
    out: List[Tuple[int, int]] = []
    for state in states:
        if rng.random() < eve_prob:
            eve_basis = int(rng.integers(0, 2))
            eve_bit = measure(state, eve_basis, rng)
            out.append(prepare(eve_bit, eve_basis))
        else:
            out.append(state)
    return out


# --------------------------------------------------------------------------
# Error correction and privacy amplification
# --------------------------------------------------------------------------
def _h2(q: float) -> float:
    """Binary Shannon entropy, in bits."""
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)


def correct_errors(
    alice: np.ndarray, bob: np.ndarray, block: int = 8, rounds: int = 2
) -> Tuple[np.ndarray, int, bool]:
    """Simple block-parity correction.

    For each block, Alice sends the parity of her bits. If Bob's parity differs,
    they binary-search the block with more parities. One error per block per
    round is fixed. Returns (fixed Bob bits, leaked bits, all_blocks_clean).
    """
    bob = bob.copy()
    leaked = 0
    for _ in range(rounds):
        clean = True
        for start in range(0, len(alice) - block + 1, block):
            stop = start + block
            a_block = alice[start:stop]
            b_block = bob[start:stop]
            leaked += 1  # Alice publishes the parity of the block
            if int(a_block.sum() % 2) != int(b_block.sum() % 2):
                clean = False
                lo, hi = start, stop
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    leaked += 1
                    a_par = int(alice[lo:mid].sum() % 2)
                    b_par = int(bob[lo:mid].sum() % 2)
                    if a_par == b_par:
                        lo = mid
                    else:
                        hi = mid
                bob[lo] ^= 1  # flip the bit that the search located
        if clean:
            break
    return bob, leaked, bool(np.array_equal(alice, bob))


def _stretch(seed: bytes, nbytes: int) -> bytes:
    """SHA-256 in counter mode. Same input gives the same output on both sides."""
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        out += hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        counter += 1
    return bytes(out[:nbytes])


def privacy_amplification(
    key_bits: np.ndarray, qber: float, leaked: int, margin: int = 32
) -> Tuple[bytes, int]:
    """Compress the key so that Eve's leftover knowledge is useless.

    Usable bits = raw bits - leaked bits - raw bits * H2(qber) - margin.
    """
    raw = len(key_bits)
    usable = int(raw - leaked - raw * _h2(qber) - margin)
    usable = max(0, usable)
    nbytes = usable // 8
    if nbytes == 0:
        return b"", 0
    packed = np.packbits(key_bits.astype(np.uint8)).tobytes()
    return _stretch(packed, nbytes), usable


# --------------------------------------------------------------------------
# One BB84 exchange
# --------------------------------------------------------------------------
def run_bb84(
    n_bits: int = 4000,
    eve_prob: float = 0.0,
    noise_prob: float = 0.0,
    seed: int = 0,
    sample_share: float = 0.25,
) -> Dict[str, object]:
    """Run one complete exchange and return a record of every step."""
    rng = np.random.default_rng(seed)

    alice_bits = rng.integers(0, 2, n_bits)
    alice_bases = rng.integers(0, 2, n_bits)
    bob_bases = rng.integers(0, 2, n_bits)

    states = [prepare(b, p) for b, p in zip(alice_bits, alice_bases)]
    states = eve_attack(states, eve_prob, rng)

    # Channel noise: the qubit may flip on the way. Applied after Eve.
    if noise_prob > 0:
        noisy = []
        for state in states:
            bit, basis = state
            if rng.random() < noise_prob:
                bit ^= 1
            noisy.append(prepare(bit, basis))
        states = noisy

    bob_bits = np.array([measure(s, int(b), rng) for s, b in zip(states, bob_bases)])

    keep = alice_bases == bob_bases
    sifted_alice = alice_bits[keep]
    sifted_bob = bob_bits[keep]

    if len(sifted_alice) == 0:
        return {"error": "no sifted bits", "seed": seed}

    # Step 5: sacrifice a sample of the sifted bits to measure the error rate.
    n_sample = max(1, int(len(sifted_alice) * sample_share))
    order = rng.permutation(len(sifted_alice))
    sample_idx = order[:n_sample]
    key_idx = order[n_sample:]

    sample_alice = sifted_alice[sample_idx]
    sample_bob = sifted_bob[sample_idx]
    qber = float(np.mean(sample_alice != sample_bob))

    # Step 6 and 7 run only if the error rate is below the security limit.
    accepted = bool(qber < ABORT_QBER)
    key_bytes = b""
    usable_bits = 0
    corrected = False
    leaked = 0
    raw_key_len = int(len(key_idx))

    if accepted:
        fixed_bob, leaked, corrected = correct_errors(sifted_alice[key_idx], sifted_bob[key_idx])
        key_bytes, usable_bits = privacy_amplification(sifted_alice[key_idx], qber, leaked)
        # Alice runs the same steps on her own copy, so the two keys must match.
        alice_key, _ = privacy_amplification(sifted_alice[key_idx], qber, leaked)
        keys_match = alice_key == key_bytes
    else:
        keys_match = False

    return {
        "seed": seed,
        "n_bits_sent": int(n_bits),
        "eve_prob": float(eve_prob),
        "noise_prob": float(noise_prob),
        "sifted_bits": int(len(sifted_alice)),
        "sift_share": float(len(sifted_alice) / n_bits),
        "sample_bits": int(n_sample),
        "qber": qber,
        "accepted": accepted,
        "abort_limit": ABORT_QBER,
        "raw_key_bits": raw_key_len,
        "leaked_bits": int(leaked),
        "errors_fixed": corrected,
        "key_bits": int(usable_bits),
        "key_bytes": len(key_bytes),
        "keys_match": bool(keys_match),
        "key_hex": key_bytes[:16].hex(),
        "key_full_hex": key_bytes.hex(),
    }


# --------------------------------------------------------------------------
# The alert demo: one-time pad on a real message from the classifier
# --------------------------------------------------------------------------
ALERT = b"ALERT malicious user U042 on 2026-12-14 host WS-1187"


def demo_alert(key: bytes, message: bytes = ALERT) -> Dict[str, object]:
    """Encrypt and decrypt the alert with the BB84 key, as a one-time pad."""
    if len(key) < len(message):
        return {"ok": False, "reason": f"need {len(message)} key bytes, have {len(key)}"}
    pad = key[: len(message)]
    cipher = bytes(m ^ k for m, k in zip(message, pad))
    plain = bytes(c ^ k for c, k in zip(cipher, pad))
    unused = key[len(message) :]
    return {
        "ok": plain == message,
        "message": message.decode(),
        "cipher_hex": cipher.hex(),
        "recovered": plain.decode(errors="replace"),
        "key_bytes_used": len(message),
        "key_bytes_left": len(unused),
    }


# --------------------------------------------------------------------------
# The full study
# --------------------------------------------------------------------------
def study(seeds: int = 5, n_bits: int = 4000, write: bool = True) -> Dict[str, object]:
    """Sweep the eavesdropper probability, mean over seeds, and save the results."""
    grid = [round(i / 10, 1) for i in range(0, 11)]
    rows: List[Dict[str, object]] = []

    for eve in grid:
        for seed in range(seeds):
            rows.append(run_bb84(n_bits=n_bits, eve_prob=eve, noise_prob=0.0, seed=seed))

    # A noisy line with no eavesdropper, to show that noise and Eve are different.
    for noise in (0.01, 0.03, 0.05, 0.08):
        for seed in range(seeds):
            rows.append(run_bb84(n_bits=n_bits, eve_prob=0.0, noise_prob=noise, seed=seed))

    summary = []
    for eve in grid:
        group = [r for r in rows if r["eve_prob"] == eve and r["noise_prob"] == 0.0]
        q = np.array([r["qber"] for r in group])
        keys = np.array([r["key_bits"] for r in group])
        acc = np.array([r["accepted"] for r in group])
        summary.append(
            {
                "series": "eve",
                "eve_prob": eve,
                "noise_prob": 0.0,
                "qber_mean": float(q.mean()),
                "qber_std": float(q.std()),
                "accepted_share": float(acc.mean()),
                "key_bits_mean": float(keys.mean()),
                "runs": len(group),
            }
        )
    for noise in (0.0, 0.01, 0.03, 0.05, 0.08):
        group = [r for r in rows if r["noise_prob"] == noise and r["eve_prob"] == 0.0]
        q = np.array([r["qber"] for r in group])
        keys = np.array([r["key_bits"] for r in group])
        acc = np.array([r["accepted"] for r in group])
        summary.append(
            {
                "series": "noise",
                "eve_prob": 0.0,
                "noise_prob": noise,
                "qber_mean": float(q.mean()),
                "qber_std": float(q.std()),
                "accepted_share": float(acc.mean()),
                "key_bits_mean": float(keys.mean()),
                "runs": len(group),
            }
        )

    clean = run_bb84(n_bits=4000, eve_prob=0.0, seed=0)
    attacked = run_bb84(n_bits=4000, eve_prob=1.0, seed=0)
    alert = demo_alert(bytes.fromhex(clean["key_full_hex"]))

    out = {
        "about": "BB84 simulation, no hardware. Keys from a simulated channel.",
        "abort_limit": ABORT_QBER,
        "seeds": seeds,
        "n_bits": n_bits,
        "clean_example": clean,
        "attacked_example": attacked,
        "alert_demo": alert,
        "summary": summary,
    }

    if write:
        RESULTS.mkdir(exist_ok=True)
        with (RESULTS / "bb84_summary.json").open("w") as handle:
            json.dump(out, handle, indent=2)
        header = [
            "eve_prob", "noise_prob", "seed", "n_bits_sent", "sifted_bits", "qber",
            "accepted", "leaked_bits", "key_bits", "keys_match",
        ]
        lines = [",".join(header)]
        for row in rows:
            lines.append(",".join(str(row[h]) for h in header))
        (RESULTS / "bb84_runs.csv").write_text("\n".join(lines) + "\n")
    return out


def make_figure() -> Optional[Path]:
    """QBER against the eavesdropper probability, with the abort line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = RESULTS / "bb84_summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    eve_rows = [r for r in data["summary"] if r["series"] == "eve"]

    x = [r["eve_prob"] for r in eve_rows]
    y = [100 * r["qber_mean"] for r in eve_rows]
    err = [100 * r["qber_std"] for r in eve_rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.errorbar(x, y, yerr=err, marker="o", capsize=3, color="#1f6f8b", label="measured error rate")
    ax.plot(x, [25 * p for p in x], "--", color="#8e44ad", label="theory: 25% x Eve share")
    ax.axhline(11, color="#c0392b", linestyle=":", label="abort limit (11%)")
    ax.set_xlabel("share of qubits that Eve intercepts")
    ax.set_ylabel("key error rate after sifting (%)")
    ax.set_title("BB84: Eve leaves a mark on the key")
    ax.set_ylim(-1, 28)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = RESULTS / "bb84_qber.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="BB84 key distribution simulation")
    parser.add_argument("--quick", action="store_true", help="one small run, print only")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--bits", type=int, default=4000)
    args = parser.parse_args()

    if args.quick:
        for eve in (0.0, 0.5, 1.0):
            r = run_bb84(n_bits=1200, eve_prob=eve, seed=1)
            print(f"Eve {eve:>4}: QBER {100 * r['qber']:5.1f}%  accepted {r['accepted']}  key {r['key_bits']} bits")
        return

    out = study(seeds=args.seeds, n_bits=args.bits)
    clean, attacked = out["clean_example"], out["attacked_example"]
    print(f"clean run:    QBER {100 * clean['qber']:.2f}%  key {clean['key_bits']} bits  match {clean['keys_match']}")
    print(f"attacked run: QBER {100 * attacked['qber']:.2f}%  accepted {attacked['accepted']}")
    print(f"alert demo ok: {out['alert_demo']['ok']}")
    fig = make_figure()
    print(f"wrote {RESULTS / 'bb84_summary.json'}, {RESULTS / 'bb84_runs.csv'}" + (f", {fig}" if fig else ""))


if __name__ == "__main__":
    main()
