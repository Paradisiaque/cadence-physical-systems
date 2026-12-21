"""Operator checks shared by the original single step and the three-slot policy."""
from serial.tools.list_ports import comports

from .xrp_step import WHEEL_PORTS


def wheel_ports():
    return dict(left=WHEEL_PORTS[0], right=WHEEL_PORTS[1])


def wheel_wiring():
    names = {1: "Motor L", 2: "Motor R", 3: "Motor 3", 4: "Motor 4"}
    return f"Left wheel on {names[WHEEL_PORTS[0]]}. Right wheel on {names[WHEEL_PORTS[1]]}."


CLEAR_WHEELS = f"""
def _clear_wheels():
    if board.are_motors_powered() or board.is_button_pressed():
        raise RuntimeError("Power must be OFF and USER released")
    from XRPLib.encoded_motor import EncodedMotor
    for index in {WHEEL_PORTS!r}:
        motor = EncodedMotor.get_default_encoded_motor(index)
        motor.set_speed(0)
        motor.set_effort(0)
    if board.are_motors_powered() or board.is_button_pressed():
        raise RuntimeError("Switch or USER changed")
    print("wheels at zero")
_clear_wheels()
"""


def controller_identity(robot):
    # Compare device identity in memory. Do not log hardware identifiers.
    ports=[p for p in comports() if p.device==robot.name and (p.vid,p.pid)==(0x1B4F,0x0046)]
    if len(ports)!=1 or not ports[0].serial_number:
        raise RuntimeError("Cannot verify XRP identity.")
    return ports[0].serial_number,ports[0].location,robot.machine,robot.library


def confirm_action(requested, *, effort_pct=None):
    port=degrees=0
    if requested=="signal":
        print("Arm only. Check that the arm is unloaded and free to swing. The servo may move quickly from any start angle, then relax.")
        port=int(input("Which numbered servo socket is actually wired (1–4)? "))
        degrees=int(input("Enter a previously checked safe angle from 70 to 110 degrees. Press Return to cancel. "))
        if port not in (1,2,3,4) or not 70<=degrees<=110:
            raise RuntimeError("Invalid servo setup.")
        print(f"One 300 ms command to servo {port} at {degrees} degrees, then release.")
    else:
        print(wheel_wiring())
        if effort_pct is None:
            print("One 100 ms wheel pulse at 28% effort. A turn drives only the opposite wheel.")
        else:
            left,right=effort_pct
            print(f"One 100 ms Forward pulse. Left {left}% effort, right {right}% effort.")
    print("Clear the arm and wheels. For first tests, support the chassis securely with wheels clear. Leave USB slack. Keep the power switch within reach.")
    if input(f"Type {requested.upper()} for this single action, or Return to cancel. ").strip()!=requested.upper():
        raise RuntimeError("Cancelled.")
    return port,degrees
