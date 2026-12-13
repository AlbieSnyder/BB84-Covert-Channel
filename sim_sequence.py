"""
SeQUeNCe backend: the basis-misreporting covert channel inside SeQUeNCe's BB84.

Only Alice's basis announcement (the BASIS_LIST message) is changed. The quantum
layer (weak coherent pulse source, lossy fiber, polarization errors, detectors)
is SeQUeNCe's. One call to run_session() simulates one QKD session, which here
means one sifted key block of `block` bits.

Announcement conventions
------------------------
"all":      Alice announces her basis for every pulse she sent (SeQUeNCe's
            default). The trigger runs over every pulse, so the covert capacity
            per pulse does not depend on channel loss.
"detected": Bob first announces which pulses he detected, and bases are only
            exchanged for those. The trigger runs over detected pulses only, so
            capacity per pulse scales with the detection rate. SeQUeNCe sends the
            whole basis list either way; this mode simply ignores undetected
            positions, as if they had never been announced. Alice reads Bob's
            detection pattern directly from his protocol object, standing in for
            the detection announcement a real system would send.

Physical parameters
-------------------
SeQUeNCe's own defaults (90% detector efficiency, no dark counts, mean photon
number 0.1) are not realistic. PRESETS holds sets of values from the literature;
any single value can still be overridden. "gys" is the Gobby-Yuan-Shields (2004)
benchmark:

    attenuation 0.21 dB/km, Bob's detection efficiency 4.5% (including his optics),
    dark count probability 1.7e-6 per pulse, signal mean photon number 0.48,
    misalignment error 3.3% (set through the noise level, see run_session)

Dark counts are given per pulse, as papers report them. SeQUeNCe's detectors take
a rate in counts per second and Bob assigns each detection to the pulse whose time
slot (1 / pulse frequency wide) it falls in, so the per-detector rate is
(per-pulse probability / 2 detectors) * pulse frequency.

Requires: pip install sequence   (tested with SeQUeNCe 1.3.1)
"""
import random
import numpy
from sequence.kernel.timeline import Timeline
from sequence.topology.node import QKDNode
from sequence.components.optical_channel import QuantumChannel, ClassicalChannel
from sequence.qkd.BB84 import BB84, BB84Message, BB84MsgType, pair_bb84_protocols

import covert_channel

PSK = "topsecret"

# Physical parameter sets. None means "keep SeQUeNCe's default".
PRESETS = {
    "default": {"attenuation_db_per_km": 0.2, "detector_efficiency": None,
                "dark_count_per_pulse": None, "mean_photon_num": None},
    "gys": {"attenuation_db_per_km": 0.21, "detector_efficiency": 0.045,
            "dark_count_per_pulse": 1.7e-6, "mean_photon_num": 0.48},
}


class CovertBB84(BB84):
    """
    BB84 in which Alice, when covert is enabled, overwrites the announced basis
    after each trigger with a covert bit (message bit XOR keystream); Bob reads
    those bits back from the announcement. With covert disabled the protocol is
    identical to SeQUeNCe's BB84, so both experiment arms run the same code.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # QKDNode routes a message by comparing the protocol's type with the message's
        # (BB84); a subclass needs its protocol_type set explicitly to receive them.
        self.protocol_type = BB84

    def setup_covert(self, k, session_id, msg, covert, convention):
        self.covert = covert
        self.convention = convention
        self.sm = covert_channel.CovertStateMachine(PSK, k, session_id)
        self.msg = list(msg)
        self.sent_bits = []        # Alice: covert plaintext bits, one list per batch
        self.received_bits = []    # Bob: decoded covert bits, one list per batch
        self.detection_log = []    # Bob: detection mask of each batch, in order
        self.batches_announced = 0  # Alice
        self.batches_processed = 0  # Bob
        self.pulses_processed = 0   # Bob: pulses in batches he processed
        self.detected_processed = 0  # Bob: detected pulses in batches he processed

    def _stream(self, n_pulses, mask):
        """Positions the trigger runs over in one batch, in order."""
        if self.convention == "all":
            return list(range(n_pulses))
        return [i for i in range(n_pulses) if mask[i]]

    def end_photon_pulse(self):
        # Bob: record each new batch's detection pattern (needed for "detected").
        # Slots beyond Bob's measurement-basis list do not count (see _trim_extra_slot).
        before = len(self.bit_lists) if self.bit_lists is not None else 0
        super().end_photon_pulse()
        if self.bit_lists is not None and len(self.bit_lists) > before:
            n_measured = int(self.light_time * self.ls_freq)
            self.detection_log.append([b != -1 and i < n_measured
                                       for i, b in enumerate(self.bit_lists[-1])])

    def _trim_extra_slot(self):
        """
        Works around an off-by-one in SeQUeNCe 1.3.1 (still present on its GitHub
        main branch in December 2026). Alice's batch and Bob's detection list have
        round(light_time * frequency) slots, but Bob's measurement-basis list has
        int(light_time * frequency). When that product's fractional part is 0.5 or more
        (e.g. 2,048-bit keys with mean photon number 0.48: 4,266.67 slots), round()
        and int() differ by one and Bob's list is one slot short,
        and a click in that last, partial slot (almost always a dark count) makes
        BB84.received_message index past the end of it and crash. The slot has no
        measurement basis, so it is treated as not detected. Batches without such a
        click are unaffected, so results from runs that completed are unchanged.
        """
        n_measured = len(self.basis_lists[0])
        bits = self.bit_lists[0]
        if len(bits) > n_measured and any(b != -1 for b in bits[n_measured:]):
            self.bit_lists[0] = list(bits[:n_measured]) + [-1] * (len(bits) - n_measured)

    def received_message(self, src, msg):
        live = self.working and self.owner.timeline.now() < self.end_run_times[0]

        if live and self.covert and msg.msg_type is BB84MsgType.RECEIVED_QUBITS:
            # Alice: announce bases, forcing the basis after each trigger to a covert bit
            bases = list(self.basis_lists.pop(0))
            mask = None
            if self.convention == "detected":
                mask = self.another.detection_log[self.batches_announced]
            stream = self._stream(len(bases), mask)
            sent = []
            for j in range(len(stream) - 1):
                if self.sm.feed(int(bases[stream[j]])):
                    covert_index = sum(len(s) for s in self.sent_bits) + len(sent)
                    plain = self.msg[covert_index] if covert_index < len(self.msg) else 0
                    bases[stream[j + 1]] = plain ^ self.sm.next_keystream_bit()
                    sent.append(plain)
            self.sent_bits.append(sent)
            self.batches_announced += 1
            self.owner.send_message(self.another.owner.name,
                                    BB84Message(BB84MsgType.BASIS_LIST, self.another.name, bases=bases))
            return

        if live and msg.msg_type is BB84MsgType.BASIS_LIST:
            self._trim_extra_slot()
            # Bob: record what he processes; when covert, decode the covert bits
            mask = self.detection_log[self.batches_processed]
            self.pulses_processed += len(msg.bases)
            self.detected_processed += sum(mask)
            if self.covert:
                stream = self._stream(len(msg.bases), mask)
                got = []
                for j in range(len(stream) - 1):
                    if self.sm.feed(int(msg.bases[stream[j]])):
                        got.append(int(msg.bases[stream[j + 1]]) ^ self.sm.next_keystream_bit())
                self.received_bits.append(got)
            self.batches_processed += 1

        super().received_message(src, msg)


def run_session(k, covert, session_id, seed, block, qber, jitter, distance_km,
                convention="all", msg=(), preset="default", attenuation_db_per_km=None,
                detector_efficiency=None, dark_count_per_pulse=None, mean_photon_num=None):
    """
    Simulates one QKD session producing one sifted key block of `block` bits.

    qber:   target mean QBER from misalignment/channel noise (fraction), e.g. 0.033
            for GYS. Each session draws its own error level uniformly from
            qber * (1 +/- jitter), set through the fiber's polarization fidelity
            F = 1 - 2 * qber_session (a polarization error randomizes the state, so it
            causes a bit error half the time). Dark counts add errors on top of this.
    preset: name of a parameter set in PRESETS; the four keyword arguments after it
            override single values from the preset.

    Returns a dict with the session's QBER, error positions, trigger and pulse counts,
    and a check that every covert bit Bob decoded matches what Alice sent.
    """
    params = dict(PRESETS[preset])
    for name, value in (("attenuation_db_per_km", attenuation_db_per_km),
                        ("detector_efficiency", detector_efficiency),
                        ("dark_count_per_pulse", dark_count_per_pulse),
                        ("mean_photon_num", mean_photon_num)):
        if value is not None:
            params[name] = value

    numpy.random.seed(seed)        # SeQUeNCe draws bases and bits from numpy's global generator
    random.seed(seed)
    session_qber = qber * (1 + numpy.random.uniform(-jitter, jitter)) if qber > 0 else 0.0
    fidelity = 1 - 2 * session_qber

    tl = Timeline(1e12)
    alice = QKDNode("alice", tl, stack_size=1)
    bob = QKDNode("bob", tl, stack_size=1)
    alice.set_seed(seed)
    bob.set_seed(seed + 1)
    for node in (alice, bob):
        old = node.protocol_stack[0]
        new = CovertBB84(node, old.name, old.ls_name, old.qsd_name, role=old.role)
        node.protocol_stack[0] = new
        node.protocols[node.protocols.index(old)] = new
    pair_bb84_protocols(alice.protocol_stack[0], bob.protocol_stack[0])

    # physical parameters: Alice's source, Bob's two detectors
    source = alice.components[alice.protocol_stack[0].ls_name]
    if params["mean_photon_num"] is not None:
        source.mean_photon_num = params["mean_photon_num"]
    for detector in bob.components[bob.protocol_stack[0].qsd_name].detectors:
        if params["detector_efficiency"] is not None:
            detector.efficiency = params["detector_efficiency"]
        if params["dark_count_per_pulse"] is not None:
            detector.dark_count = params["dark_count_per_pulse"] / 2 * source.frequency
    a, b = alice.protocol_stack[0], bob.protocol_stack[0]
    for p in (a, b):
        p.setup_covert(k, session_id, msg, covert, convention)

    distance = distance_km * 1000
    for src, dst in [(alice, bob), (bob, alice)]:
        QuantumChannel(f"qc_{src.name}", tl, distance=distance, attenuation=params["attenuation_db_per_km"] / 1000,
                       polarization_fidelity=fidelity).set_ends(src, dst.name)
        # no explicit delay: SeQUeNCe derives it from the distance and the speed of light in
        # fiber, as on a real link. (An artificial 1 ms delay, used in SeQUeNCe's examples,
        # left extra batches in flight and inflated the pulses per key block by about 25%.)
        ClassicalChannel(f"cc_{src.name}", tl, distance=distance).set_ends(src, dst.name)

    tl.init()
    a.push(block, 1)
    tl.run()

    # error positions within the key block (SeQUeNCe compares the full keys)
    diff = bin(a.key ^ b.key)[2:].zfill(block)
    error_locations = [i for i, c in enumerate(diff) if c == "1"]

    # covert bits Bob decoded vs what Alice sent, over the batches Bob processed
    sent = [x for batch in a.sent_bits[:b.batches_processed] for x in batch] if covert else []
    got = [x for batch in b.received_bits for x in batch] if covert else []
    covert_bit_errors = sum(x != y for x, y in zip(sent, got)) + abs(len(sent) - len(got))

    stream = b.pulses_processed if convention == "all" else b.detected_processed
    return {
        "qber": a.error_rates[0],
        "error_locations": error_locations,
        "compared_bits": block,
        "triggers": len(got),
        "stream_length": stream,
        "pulses": b.pulses_processed,
        "detected": b.detected_processed,
        "covert_bit_errors": covert_bit_errors,
        "session_qber_target": session_qber,
        "params": params,
    }