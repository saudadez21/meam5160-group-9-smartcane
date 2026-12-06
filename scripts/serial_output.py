"""Send each live decision as one text line on a serial port (UART or USB serial)."""

import os
import termios

BAUD_RATES = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
}


def decision_line(number, row):
    """One short ASCII line per frame, e.g.
    '00214,go straight,L0.13,C0.84,R0.55,ToF clear/clear/clear'."""
    scores = ",".join(
        f"{key[0].upper()}{row[key]:.2f}"
        if row[key] is not None
        else f"{key[0].upper()}-"
        for key in ("left", "center", "right")
    )
    line = f"{number:05d},{row['decision']},{scores}"
    if row.get("tof_frames") is not None:
        if row.get("tof_center") is None:
            line += ",ToF none"
        else:
            labels = (row[f"tof_{name}"] for name in ("left", "center", "right"))
            line += ",ToF " + "/".join(labels)
    return line + "\r\n"


class SerialOutput:
    """Write-only raw serial port. Lines that do not fit in the driver's buffer
    (nothing reading, flow control) are dropped so the live loop never blocks."""

    def __init__(self, device, baud=115200):
        if baud not in BAUD_RATES:
            raise ValueError(f"--baud must be one of {sorted(BAUD_RATES)}")
        self.device = device
        self.baud = baud
        self.fd = None
        self.dropped = 0

    def __enter__(self):
        self.fd = os.open(self.device, os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            if os.isatty(self.fd):
                attrs = termios.tcgetattr(self.fd)
                attrs[1] &= ~termios.OPOST  # send bytes as they are
                attrs[2] = (attrs[2] & ~(termios.CSIZE | termios.PARENB)) | (
                    termios.CS8 | termios.CLOCAL
                )
                attrs[2] &= ~termios.CSTOPB
                attrs[4] = attrs[5] = BAUD_RATES[self.baud]
                termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc):
        os.close(self.fd)

    def send(self, text):
        data = text.encode("ascii", "replace")
        try:
            written = os.write(self.fd, data)
        except BlockingIOError:
            written = 0
        if written < len(data):
            self.dropped += 1
