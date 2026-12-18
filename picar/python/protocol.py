"""Strict, bounded local NDJSON protocol. No hardware imports."""
import json
import math


class ProtocolError(ValueError):
    pass


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def positive_sequence(value):
    return type(value) is int and 0 < value <= 2**53 - 1


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("duplicate_json_key")
        result[key] = value
    return result


def _constant(_value):
    raise ProtocolError("nonfinite_json_number")


def decode_line(line):
    if len(line) + 1 > 4096:
        raise ProtocolError("oversize_frame")
    try:
        value = json.loads(line.decode("utf-8"), object_pairs_hook=_object,
                           parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProtocolError("invalid_json") from exc
    if type(value) is not dict:
        raise ProtocolError("expected_object")
    return value


def encode_line(value):
    data = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    if len(data) > 4096:
        raise ProtocolError("oversize_frame")
    return data


class Framer:
    """One connection's partial frame buffer; discard the object on reconnect."""
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk):
        frames = []
        for part in chunk.splitlines(keepends=True):
            self.buffer.extend(part)
            if len(self.buffer) > 4096:
                raise ProtocolError("oversize_frame")
            if self.buffer.endswith(b"\n"):
                frames.append(decode_line(bytes(self.buffer[:-1])))
                self.buffer.clear()
            elif len(self.buffer) >= 4096:
                raise ProtocolError("oversize_frame")
        return frames


COMMAND_FIELDS = {"type", "version", "session", "seq", "ts_ms", "obs_seq",
                  "action", "steering_deg", "motor", "state", "reason"}


def validate_command(message):
    if set(message) != COMMAND_FIELDS:
        raise ProtocolError("command_fields")
    if message["type"] != "command" or type(message["version"]) is not int or message["version"] != 1:
        raise ProtocolError("command_version")
    if not isinstance(message["session"], str) or not 1 <= len(message["session"]) <= 128:
        raise ProtocolError("command_session")
    if not positive_sequence(message["seq"]) or not positive_sequence(message["obs_seq"]):
        raise ProtocolError("command_sequence")
    for field in ("ts_ms", "steering_deg", "motor"):
        if not finite_number(message[field]):
            raise ProtocolError("command_number")
    if message["action"] not in ("hold", "arm", "disarm"):
        raise ProtocolError("command_action")
    if message["state"] not in ("DISARMED", "READY", "APPROACHING", "STOPPED", "FAULT"):
        raise ProtocolError("command_state")
    reason = message["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason) <= 64 or any(
            not ("a" <= char <= "z" or "0" <= char <= "9" or char == "_") for char in reason):
        raise ProtocolError("command_reason")
    return message
