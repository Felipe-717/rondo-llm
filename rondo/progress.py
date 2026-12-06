"""One-line progress with ETA for long scripts; output is flushed so tmux/tee show it live."""

import sys
import time


def fmt_duration(seconds):
    if seconds is None or seconds != seconds or seconds < 0 or seconds == float("inf"):
        return "--:--:--"
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def progress_line(label, done, total, elapsed, extra="", start=0):
    """done/total, where `done - start` units took `elapsed` seconds in this run (start>0 after a resume); ETA assumes the average pace so far continues."""
    eta = elapsed / (done - start) * (total - done) if done > start and total else None
    pct = f"{100 * done / total:5.1f}%" if total else "  n/a"
    line = f"[{label}] {done}/{total} {pct} | elapsed {fmt_duration(elapsed)} | ETA {fmt_duration(eta)}"
    return f"{line} | {extra}" if extra else line


def emit(line):
    print(line, file=sys.stderr, flush=True)


class Ticker:
    """True at most once per `interval` seconds, for loops with no natural step boundary."""

    def __init__(self, interval=10.0):
        self.interval, self.last = interval, time.monotonic()

    def due(self):
        now = time.monotonic()
        if now - self.last >= self.interval:
            self.last = now
            return True
        return False
