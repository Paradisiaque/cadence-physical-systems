"""Teach the two existing drive pairs on a full XRPBrain. No controller I/O.

The winner in each pair still specifies the binary command. Only in the
attended balance study, a difference in drive-minus-stop margins also codes
a signed trim. Decoder output is never a dispatch authorization.
"""
from dataclasses import asdict
import math
from time import perf_counter

import numpy as np

from .network import encode

# One trim level = one percentage point of reduction on the faster side.
# These are encoding parameters, not a motor calibration or a speed estimate.
MARGIN_STEP = .20
FORWARD_MARGIN = .55
ARM_REST_MARGIN = -.78


def decode_trim(margins):
    """Return an unbounded code. The caller must refuse out-of-range values."""
    if len(margins) != 3 or not all(math.isfinite(m) for m in margins):
        raise ValueError("Need three finite motor margins.")
    return round(float(margins[0] - margins[1]) / MARGIN_STEP)


def readout(model, row):
    """Score a single independent cue with all three slots and no carried state."""
    model.reset()
    try:
        decision = model.observe(row)
        if not decision.qualified or decision.slots is None:
            raise ValueError(decision.reason or "Unsettled XRPBrain.")
        b = model.brain
        values = b.basal_ganglia.state.activation[0, b.motor_index].reshape(3, 2)
        if tuple(values.argmax(axis=1)) != decision.slots:
            raise ValueError("Motor winners do not match the settled state.")
        margins = (values[:,1] - values[:,0]).tolist()
        return dict(asdict(decision), slots=list(decision.slots), margins=margins,
                    trim=decode_trim(margins))
    finally:
        model.reset()


def teach_effort(model, cue, target_trim):
    """One encoder-labeled lesson, using the full graph's native soft targets."""
    if type(target_trim) is not int or not -2 <= target_trim <= 2:
        raise ValueError("Trim must be a whole number from -2 to 2.")
    counts = cue.get("delta_encoder_counts")
    if (cue.get("previous") != "forward" or type(counts) is not list or len(counts) != 2
            or any(type(n) is not int or not 5 <= n <= 120 for n in counts)):
        raise ValueError("Expected a completed forward response from both encoders.")
    before = readout(model, cue)
    if before["choice"] != "forward" or before["slots"] != [1,1,0]:
        raise ValueError("Full model refused the raised Forward pose.")
    # For two neurons, softmax(active, inactive) depends on their margin.
    # All wheel targets keep Drive ahead of Stop. The arm target remains Rest.
    margins = np.array([FORWARD_MARGIN + MARGIN_STEP * min(target_trim, 0),
                        FORWARD_MARGIN - MARGIN_STEP * max(target_trim, 0),
                        ARM_REST_MARGIN])
    p = 1 / (1 + np.exp(-margins / model.brain.learner.config.temperature))
    targets = np.column_stack((1 - p, p)).reshape(1, 6)
    x = encode(cue)
    start = perf_counter()
    for epoch in range(1, 65):
        report = model.brain.lesson(x, targets=targets, record_demo=False)
        if not report["accepted"] or not report["qualified"]:
            raise ValueError("Full network refused the wheel lesson.")
        after = readout(model, cue)
        if after["choice"] != "forward" or after["slots"] != [1,1,0]:
            raise ValueError("Wheel lesson changed drive or arm state.")
        difference = after["margins"][0] - after["margins"][1]
        if epoch >= 2 and abs(difference - target_trim * MARGIN_STEP) < MARGIN_STEP / 4:
            break
    return dict(before=before, after=after, target=target_trim,
                targets=targets[0].tolist(), epochs=epoch,
                learn_ms=(perf_counter()-start)*1000)
