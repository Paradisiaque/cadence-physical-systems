"""Optional board-side IMU functions for the temporary xrp.SENSORS namespace.

XRPLib 2.0.0 calibrates its IMU singleton on first use. Keep the board level
and stationary during installation and allow at least a second for calibration.
get_acc_gyro_rates() reads the three acceleration axes in mg and the three
angular rates in millidegrees per second. Return g and degrees per second.
https://github.com/Open-STEM/XRP_MicroPython/blob/v2.0.0/XRPLib/imu.py
"""

IMU_SOURCE = """
_imu = None

def _check_imu_setup():
    if board.are_motors_powered() is not False or board.is_button_pressed() is not False:
        raise RuntimeError("IMU setup requires motor power OFF and USER released")

def install_imu():
    global _imu
    _imu = None
    _check_imu_setup()
    from XRPLib.imu import IMU
    sensor = IMU.get_default_imu()
    if not sensor.is_connected():
        raise RuntimeError("IMU identity check failed")
    _check_imu_setup()
    _imu = sensor

def sample_imu():
    if _imu is None:
        raise RuntimeError("IMU setup required")
    import math
    (ax, ay, az), (gx, gy, gz) = _imu.get_acc_gyro_rates()
    axes = (ax, ay, az, gx, gy, gz)
    for value in axes:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Invalid IMU reading")
    return [value / 1000.0 for value in axes]
"""
