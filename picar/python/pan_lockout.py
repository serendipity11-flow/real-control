"""Keep the damaged P0 pan servo inactive, including during vendor startup.

PiCar-X constructs and centres its servos inside __init__, before callers can
disable one. Run that initializer with private Servo/PWM factories instead of
patching the vendor module globally or duplicating its hardware setup. This
adapter supports the inspected SunFounder P0/P1/P2 constructor layout only.
"""
import ast
import inspect
import textwrap
from types import FunctionType


class DisabledPan:
    """No angle commands; the only physical channel write is PWM zero."""

    def __init__(self, pwm):
        self._pwm = pwm

    def angle(self, _angle):
        # Vendor initialization, reset and calibration all reach this method.
        pass

    def disable(self):
        self._pwm.pulse_width(0)


def _validated_initializer(picarx_type):
    initializer = picarx_type.__init__
    error = "Unsupported Picarx pan initialization; inspect installed source before running hardware."
    if not isinstance(initializer, FunctionType):
        raise RuntimeError(error)
    parameters = inspect.signature(initializer).parameters
    if not {"config", "servo_pins"} <= parameters.keys():
        raise RuntimeError(error)
    if any(not callable(initializer.__globals__.get(name)) for name in ("Servo", "PWM")):
        raise RuntimeError(error)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(initializer)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise RuntimeError(error) from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RuntimeError(error)
    function = tree.body[0]
    expected = [ast.parse(f"self.{name} = Servo(servo_pins[{index}])").body[0]
                for index, name in enumerate(("cam_pan", "cam_tilt", "dir_servo_pin"))]
    statements = [ast.dump(node) for node in function.body]
    try:
        positions = [statements.index(ast.dump(node)) for node in expected]
        reset_position = statements.index(ast.dump(ast.parse("utils.reset_mcu()").body[0]))
    except ValueError as exc:
        raise RuntimeError(error) from exc
    # Require the known reset-before-servo ordering. In particular, do not let
    # a changed constructor create a pan Servo or reuse a stale pulse first.
    if not reset_position < positions[0] < positions[1] < positions[2]:
        raise RuntimeError(error)
    servo_calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "Servo"]
    if len(servo_calls) != 3:
        raise RuntimeError(error)
    # Local imports/rebindings would bypass our private factories.
    bindings = (initializer.__code__.co_varnames + initializer.__code__.co_freevars
                + initializer.__code__.co_cellvars)
    if {"Servo", "PWM"} & set(bindings):
        raise RuntimeError(error)
    return initializer


def initialize_without_pan(car, picarx_type, config_path, register_pan):
    initializer = _validated_initializer(picarx_type)
    vendor_servo = initializer.__globals__["Servo"]
    vendor_pwm = initializer.__globals__["PWM"]

    def servo(channel, *args, **kwargs):
        if channel in ("P0", 0):
            # The vendor MCU reset has already run. Use PWM, never Servo, to
            # explicitly clear P0 without issuing an angle or holding torque.
            pan = DisabledPan(vendor_pwm(channel, *args, **kwargs))
            register_pan(pan)  # Retain it for cleanup even if the write fails.
            pan.disable()
            return pan
        return vendor_servo(channel, *args, **kwargs)

    def pwm(channel, *args, **kwargs):
        if channel in ("P0", 0):
            raise RuntimeError("Picarx attempted direct PWM access to disabled camera pan")
        return vendor_pwm(channel, *args, **kwargs)

    private_globals = dict(initializer.__globals__, Servo=servo, PWM=pwm)
    initialize = FunctionType(initializer.__code__, private_globals,
                              initializer.__name__, initializer.__defaults__, initializer.__closure__)
    initialize.__kwdefaults__ = initializer.__kwdefaults__
    initialize(car, servo_pins=["P0", "P1", "P2"], config=config_path)
    if not isinstance(car.cam_pan, DisabledPan):
        raise RuntimeError("Picarx replaced the disabled camera pan adapter")
