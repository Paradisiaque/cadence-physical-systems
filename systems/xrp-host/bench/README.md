# Early XRP wheel checks

The [pulse table](pulses.json) contains **15 physical Forward commands with returned encoder readings**. Fourteen ran with the wheels raised and one ran on the floor. The first raised test returned no change on the left encoder. After moving the left cable to Motor 3, both counters changed on every completed pulse in this set.

| Rows | Test | Signed changes in encoder counts, left / right |
|---|---|---|
| 1 | First raised check, Motor L and Motor R | 0 / +35 |
| 2–13 | Raised calibration, Motor 3 and Motor R | +34 to +49 / +31 to +49 |
| 14 | First floor check | +12 / +23 |
| 15 | Raised Bluetooth check | +34 / +43 |

## Wiring and calibration

On the first command the operator saw no wheel motion. With motor power off, manual left-wheel rotation gave 0 / 0 counts, and manual right-wheel rotation gave 0 / +122. After moving the left connection to Motor 3, a manual left turn gave +158 / 0. This isolates a difference in the signal path. The exact component at fault remains unknown. These manual checks are separate from the pulse table.

The raised calibration varied the requested effort by one percentage point on one wheel in rows 4 and 8. Across rows 2–13, six of twelve absolute left–right differences fell within two counts, including four exact matches. This applies a common descriptive threshold across the series. The small number of unequal-effort tests cannot establish a reliable correction. An additional attempt before the completed second row had an unconfirmed outcome and no measured count pair. It is excluded from all totals.

Before the floor check, the stored Stop and Forward calibration checks passed, followed by 20 fresh Forward readings. The operator estimated about 1.5 cm of forward movement with left drift. The right encoder gained 11 more counts than the left. One observation cannot establish a persistent bias. Raised-wheel results cannot establish ground travel.

## Bluetooth and servo evidence

Twenty physical Bluetooth readings with motor power off yielded 20 Stop decisions from the full network. With the wheels raised, both models selected Forward in five checks before the separate Bluetooth wheel pulse in row 15.

**Servo evidence here is simulated only.** The [mock Bluetooth test](../test_bluetooth_bench.py) checks a 90° command and release on a simulated servo with unchanged wheel counters. The diagnostic specifies Servo 1 and a 300 ms command. These records contain no physical servo actuation or measured arm angle. The mock test depends on optional stand calibration files, so the public check below uses only the pulse table.

## How to read and verify the table

Indices are release ordinals. All two-value fields put the physical left wheel first. Port numbers 1, 2 and 3 correspond to Motor L, Motor R and Motor 3. The first row uses the documented connector labels because that command predates the explicit port field. Row 15 uses the documented Bluetooth effort and pulse setting alongside the returned count pair.

The board requested a 100 ms drive interval on every row. Effort is a percentage of the requested motor command. Neither setting measures elapsed motion or wheel speed. The stand calibration and floor routine sampled after zeroing both drivers and allowing 160 ms for coasting. The outcome `finished` means the command returned a result. It does not certify wheel travel.

Run `python -B check.py` from this folder. The check uses only the Python standard library and the public JSON. It checks every field and signed count pair against the extracted values and recomputes the calibration totals. It cannot authenticate the original recording or reproduce a physical measurement.
