"""Golden-reference assets for the MoMQGE v1 -> v2 byte-identity gate.

``v1_reference.pt`` is the oracle: the v1 intermediates and parameter hashes that the gate compares
live tensors against. It was written by ``capture_v1.py``, a developer-only script that the test
suite never imports (plan §0) -- otherwise a later edit to the capture code would silently redefine
what the gate asserts.

What the script and the gate DO share is ``protocol.py``: the seed, the fixed input batch, the
name-keyed weight seeding and the hook targets. Those must agree on both sides or the comparison
measures two different experiments, but none of them produces an expectation, so the oracle stays
frozen in the ``.pt`` file.
"""
