"""Bounded read-only CC2 camera and machine telemetry transport."""
from __future__ import annotations

from http.client import HTTPConnection, HTTPException
import json
import re
import time

CAMERA_TIMEOUT_SECONDS = 2.5
MAX_CAMERA_BYTES = 2 * 1024 * 1024


def first_jpeg(response, sock, deadline):
    """Extract the first JPEG and never wait for the next multipart frame."""
    mime = (response.getheader("Content-Type") or "").lower()
    if mime.startswith("multipart/x-mixed-replace"):
        jpeg_offset = None
    elif mime.startswith("image/jpeg"):
        jpeg_offset = 0
    else:
        raise ValueError(f"unexpected camera content type: {mime or 'missing'}")
    buf = bytearray()
    image_length = None
    search_from = 0
    while len(buf) < MAX_CAMERA_BYTES:
        remain = deadline - time.monotonic()
        if remain <= 0:
            raise TimeoutError("camera frame deadline")
        sock.settimeout(remain)
        chunk = response.read1(min(16384, MAX_CAMERA_BYTES - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
        if jpeg_offset is None:
            header_end = buf.find(b"\r\n\r\n")
            delimiter_length = 4
            if header_end < 0:
                header_end = buf.find(b"\n\n")
                delimiter_length = 2
            if header_end < 0:
                if len(buf) > 8192:
                    raise ValueError("invalid camera multipart header")
                continue
            header = buf[:header_end]
            if not header.lstrip().startswith(b"--"):
                raise ValueError("camera multipart boundary missing")
            match = re.search(rb"(?im)^content-length:[ \t]*([0-9]+)[ \t]*\r?$", header)
            if match:
                image_length = int(match[1])
                if not 4 <= image_length <= MAX_CAMERA_BYTES:
                    raise ValueError("unexpected camera frame size")
            jpeg_offset = header_end + delimiter_length
            search_from = jpeg_offset + 2
        if len(buf) < jpeg_offset + 2:
            continue
        if buf[jpeg_offset:jpeg_offset + 2] != b"\xff\xd8":
            raise ValueError("camera part is missing its JPEG header")
        if image_length is not None:
            end = jpeg_offset + image_length
            if len(buf) >= end:
                if buf[end - 2:end] != b"\xff\xd9":
                    raise ValueError("camera JPEG is truncated")
                return bytes(buf[jpeg_offset:end]), len(buf)
        else:
            end = buf.find(b"\xff\xd9", max(jpeg_offset + 2, search_from))
            if end >= jpeg_offset:
                return bytes(buf[jpeg_offset:end + 2]), len(buf)
            search_from = len(buf) - 1
    raise ValueError("no full JPEG in bounded camera response")


def capture(host):
    start = time.monotonic()
    connection = HTTPConnection(host, 8080, timeout=CAMERA_TIMEOUT_SECONDS)
    try:
        connection.connect()
        sock = connection.sock
        connection.request("GET", f"/?snapshot={time.time_ns() // 1_000_000}", headers={"Connection": "close"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"camera HTTP {response.status}")
            jpeg, received = first_jpeg(response, sock, start + CAMERA_TIMEOUT_SECONDS)
    finally:
        connection.close()
    return jpeg, received, round((time.monotonic() - start) * 1000, 2)


def printer_status(host):
    connection = HTTPConnection(host, 8081, timeout=2)
    try:
        connection.request("GET", "/api/printer", headers={"Connection": "close"})
        with connection.getresponse() as response:
            if response.status != 200:
                return None
            data = response.read(512 * 1024 + 1)
            if len(data) <= 512 * 1024:
                printer = json.loads(data)
                return printer if isinstance(printer, dict) else None
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        connection.close()
    return None


def summarize_printer(printer):
    if printer is None:
        return None
    machine = printer.get("machine") or {}
    job = printer.get("print") or {}
    hardware = printer.get("hardware") or {}
    native = job.get("native") or {}
    motion = printer.get("motion") or {}
    return {"connected": printer.get("connected"),
            "last_message_age": printer.get("last_message_age"),
            "status": machine.get("status"), "status_name": machine.get("status_name"),
            "sub_status": machine.get("sub_status"), "state": job.get("state"),
            "native_state": native.get("state"), "progress": machine.get("progress"),
            "current_layer": job.get("current_layer"), "light": hardware.get("light"),
            "filename": job.get("filename") or native.get("filename"), "uuid": job.get("uuid"),
            "head": {axis: motion.get(axis) for axis in ("x", "y", "z")},
            "homed_axes": motion.get("homed_axes")}
