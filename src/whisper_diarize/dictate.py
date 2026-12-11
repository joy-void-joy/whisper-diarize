"""Hold-to-talk dictation into the focused window, through the server's live API.

Bind it in i3 (flock drops the repeats a held key sends, which would start it again):

    bindsym Control+space exec --no-startup-id flock -n $XDG_RUNTIME_DIR/whisper-dictate.lock
        .../whisper-diarize/.venv/bin/whisper-dictate

While the keys are held, the microphone streams to /api/live and a notification shows what's
been heard so far. Nothing is typed meanwhile. Once they're let go, the server transcribes the whole
recording again in one pass (live transcription ends a sentence at every pause; this joins them
back up) and the text is pasted with Shift+Insert. That pastes the PRIMARY selection in terminals
and the CLIPBOARD elsewhere, so the text goes in both, and stays there afterwards.

Argument: the keys to watch, as in the binding (default Control+space). The server's port comes
from WD_PORT, your own options (vocabulary, language...) from OPTIONS below. Standard library
only, so recording starts ~0.05 s after the key press. Needs X11, pw-record, xclip, xdotool and
notify-send.
"""

import ctypes
import ctypes.util
import html
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SERVER = f"http://127.0.0.1:{os.environ.get('WD_PORT', '5801')}"
# Your options for dictation, sent with each one (the server keeps none, so they're only yours):
# any of `whisper-diarize options`, e.g. {"hotwords": "Etherel, pyannote", "language": "fr"}.
OPTIONS = Path(
    os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config", "whisper-diarize/dictate.json"
)
RATE = 16000  # what /api/live takes: 16 kHz mono PCM16
RECORD = ["pw-record", "--rate", str(RATE), "--channels", "1", "--format", "s16", "--raw", "-"]
POLL_S = 0.05  # how often the keys are checked
SEND_S = 0.25  # audio per request
RELEASED_S = 0.1  # a held key's repeats can come as release+press pairs (xrdp): ignore those
MAX_S = 600  # in case a release is never seen
MODIFIERS = {
    "control": ("Control_L", "Control_R"),
    "ctrl": ("Control_L", "Control_R"),
    "shift": ("Shift_L", "Shift_R"),
    "mod1": ("Alt_L", "Alt_R"),
    "alt": ("Alt_L", "Alt_R"),
    "mod4": ("Super_L", "Super_R"),
    "super": ("Super_L", "Super_R"),
}


class Keys:
    """Whether a key combination is physically held, asked straight from the X server."""

    def __init__(self, combo: str):
        self.x = ctypes.CDLL(ctypes.util.find_library("X11"))
        self.x.XOpenDisplay.restype = ctypes.c_void_p
        self.x.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self.x.XStringToKeysym.restype = ctypes.c_ulong
        self.x.XkbKeycodeToKeysym.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ubyte,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.x.XkbKeycodeToKeysym.restype = ctypes.c_ulong
        self.x.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
        self.display = self.x.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("Can't open the X display")
        # Every key that types each keysym: with xrdp and a us(intl) layout, ISO_Level3_Shift (the
        # right Alt) comes from keycode 113, and from 124, which no key sends.
        keysyms = {kc: self.x.XkbKeycodeToKeysym(self.display, kc, 0, 0) for kc in range(8, 256)}
        self.groups = []  # keycodes for each part of the combination
        for part in combo.split("+"):
            wanted = {
                self.x.XStringToKeysym(n.encode()) for n in MODIFIERS.get(part.lower(), (part,))
            }
            codes = [kc for kc, keysym in keysyms.items() if keysym in wanted - {0}]
            if not codes:
                raise ValueError(f"No key {part!r} on this keyboard")
            self.groups.append(codes)

    def _down(self) -> list[bool]:
        """For each part of the combination, whether one of its keys is down."""
        state = ctypes.create_string_buffer(32)
        self.x.XQueryKeymap(self.display, state)
        return [any(state.raw[c // 8] >> (c % 8) & 1 for c in group) for group in self.groups]

    def held(self) -> bool:
        return all(self._down())

    def wait_until_released(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        while any(self._down()) and time.monotonic() < deadline:
            time.sleep(0.02)


def show(text: str, notice: str | None = None) -> None:
    """In one notification that each call replaces (like volume popups), not a new one each time."""
    text = text.strip() or "Listening…"
    if len(text) > 200:
        text = "…" + text[-200:]
    if notice:
        text += f"\n{notice}"
    hint = "string:x-canonical-private-synchronous:whisper-dictate"  # notify-osd and dunst
    body = html.escape(text, quote=False)  # notify-osd shows &#x27; (for ') as is
    subprocess.run(["notify-send", "-h", hint, "Dictating", body], check=False)


def api(path: str, body: bytes | dict = b"", **query: str | int) -> dict:
    headers = {}
    if isinstance(body, dict):
        body, headers = json.dumps(body).encode(), {"Content-Type": "application/json"}
    if secret := os.environ.get("WD_PROXY_SECRET"):
        headers["X-Proxy-Secret"] = secret
    url = f"{SERVER}/api/{path}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, body, headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:  # e.g. a mistake in OPTIONS: say what the server said
        raise RuntimeError(f"{e.code} {e.read().decode(errors='replace')[:300]}") from e


def dictate(recorder: subprocess.Popen, keys: Keys) -> str:
    """Streams the recording while the keys are held, and returns the text to paste."""
    assert recorder.stdout
    options = json.loads(OPTIONS.read_text()) if OPTIONS.exists() else {}
    session = api("live", {"options": options})["id"]
    lines: list[str] = []
    chunk, started, released_at = b"", time.monotonic(), None
    while True:
        audio = recorder.stdout.read(int(RATE * 2 * POLL_S))
        if not audio:
            raise RuntimeError("Recording stopped (pw-record exited)")
        chunk += audio
        now = time.monotonic()
        if keys.held():
            released_at = None
        elif released_at is None:
            released_at = now
        done = (released_at is not None and now - released_at >= RELEASED_S) or (
            now - started > MAX_S
        )
        if done or len(chunk) >= RATE * 2 * SEND_S:
            view = api(f"live/{session}/audio", chunk, since=len(lines))
            lines += [line["text"] for line in view["lines"]]
            show(" ".join([*lines, view["partial"]]), view["notice"])
            chunk = b""
        if done:
            break
    recorder.terminate()
    view = api(f"live/{session}/stop", since=len(lines), diarize="false", retranscribe="true")
    lines += [line["text"] for line in view["lines"]]
    return view["text"] if "text" in view else " ".join(lines)


def paste(text: str) -> None:
    for selection in ("clipboard", "primary"):
        subprocess.run(["xclip", "-selection", selection], input=text.encode(), check=True)
    subprocess.run(["xdotool", "key", "--clearmodifiers", "shift+Insert"], check=True)


def main() -> None:
    recorder = subprocess.Popen(RECORD, stdout=subprocess.PIPE)  # first: speech starts right away
    try:
        keys = Keys(sys.argv[1] if len(sys.argv) > 1 else "Control+space")
        text = dictate(recorder, keys).strip()
    except Exception as e:
        show(f"Dictation failed: {e}")
        raise
    finally:
        recorder.kill()
    if text:
        keys.wait_until_released()  # Shift+Insert with Control still down would be Ctrl+Shift+Ins
        paste(text)


if __name__ == "__main__":
    main()
