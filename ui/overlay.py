"""
ToneSpeech — pywebview Overlay Window (v2)

Hosts overlay.html inside a frameless, always-on-top transparent window
using Microsoft Edge WebView2 (built into Windows 10/11).

Key fixes in v2:
  - Transparency: forces WebView2 default background to transparent via
    a JS injection after page load (solves the white box bug).
  - Simplified pipeline integration — no SSML, just plain text + emotion.
  - Cleaner threading model.
"""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import webview

from pipeline.orchestrator import Orchestrator, PipelineStatus, PipelineState

logger = logging.getLogger(__name__)

_UI_DIR = Path(__file__).parent
_HTML = _UI_DIR / "overlay.html"


# ── Win32 overlay clipping ───────────────────────────────────────────────────
#
# WebView2 renders a white rectangular background even when pywebview's
# transparent=True is set.  CSS transparency hides it for opaque content, but
# detached rounded cards can still expose white edges in corners.
#
# SetWindowRgn tells Windows to only render pixels inside a given region.
# Anything outside that region is literally removed from the window — no white,
# no rendering at all. We call it on first load and every time the shell
# expands/collapses so the clip region always matches the visual surfaces.
#
# Coordinates are in CSS/logical pixels (same as pywebview's width/height).
# Must match the :root variables in overlay.html exactly.
#
try:
    _SCREEN_W = int(ctypes.windll.user32.GetSystemMetrics(0))
    _SCREEN_H = int(ctypes.windll.user32.GetSystemMetrics(1))
except Exception:
    _SCREEN_W = 1920
    _SCREEN_H = 1080

_WIN_W = max(1200, _SCREEN_W)
_WIN_H = max(720, _SCREEN_H)

_COLLAPSED_GEOM = {
    "x": max(16, (_WIN_W - 400) // 2),
    "y": 10,
    "w": 400,
    "h": 48,
    "r": 24,
}

_LAYOUT_GAP = 14
_SIDEBAR_W = 170
_MAIN_W = min(920, max(680, _WIN_W - (_SIDEBAR_W + _LAYOUT_GAP + 120)))
_CARD_H = min(760, max(560, _WIN_H - 120))
_LAYOUT_W = _SIDEBAR_W + _LAYOUT_GAP + _MAIN_W
_LAYOUT_X = max(16, (_WIN_W - _LAYOUT_W) // 2)
_LAYOUT_Y = max(20, (_WIN_H - _CARD_H) // 2)

_EXPANDED_SIDE_GEOM = {
    "x": _LAYOUT_X,
    "y": _LAYOUT_Y,
    "w": _SIDEBAR_W,
    "h": _CARD_H,
    "r": 16,
}

_EXPANDED_MAIN_GEOM = {
    "x": _LAYOUT_X + _SIDEBAR_W + _LAYOUT_GAP,
    "y": _LAYOUT_Y,
    "w": _MAIN_W,
    "h": _CARD_H,
    "r": 16,
}


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def _clip_window_to_pill(expanded: bool) -> None:
    """Clip the OS window region to collapsed pill or detached expanded cards.

    Uses Win32 CreateRoundRectRgn + SetWindowRgn.  Safe to call from any
    thread; FindWindowW locates the window by its title each time so we
    don't need to cache the HWND.

    All CSS geometry is in logical pixels. We derive the region scale from
    actual window size so clip math stays correct across DPI settings.
    """
    try:
        user32 = ctypes.windll.user32
        gdi32  = ctypes.windll.gdi32
        hwnd   = user32.FindWindowW(None, "ToneSpeech")
        if not hwnd:
            logger.debug("_clip_window_to_pill: HWND not found")
            return

        rect = _RECT()
        scale_x = 1.0
        scale_y = 1.0
        if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            actual_w = max(1, int(rect.right - rect.left))
            actual_h = max(1, int(rect.bottom - rect.top))
            scale_x = actual_w / max(1, _WIN_W)
            scale_y = actual_h / max(1, _WIN_H)

        scale_r = (scale_x + scale_y) / 2.0

        def sx(v: int) -> int:
            return round(v * scale_x)

        def sy(v: int) -> int:
            return round(v * scale_y)

        def sr(v: int) -> int:
            return round(v * scale_r)

        if expanded:
            side = _EXPANDED_SIDE_GEOM
            main = _EXPANDED_MAIN_GEOM
            side_rgn = gdi32.CreateRoundRectRgn(
                sx(side["x"]), sy(side["y"]),
                sx(side["x"] + side["w"]) + 1, sy(side["y"] + side["h"]) + 1,
                sr(side["r"] * 2), sr(side["r"] * 2),
            )
            main_rgn = gdi32.CreateRoundRectRgn(
                sx(main["x"]), sy(main["y"]),
                sx(main["x"] + main["w"]) + 1, sy(main["y"] + main["h"]) + 1,
                sr(main["r"] * 2), sr(main["r"] * 2),
            )
            rgn = gdi32.CreateRectRgn(0, 0, 0, 0)
            gdi32.CombineRgn(rgn, side_rgn, main_rgn, 2)  # RGN_OR
            gdi32.DeleteObject(side_rgn)
            gdi32.DeleteObject(main_rgn)
        else:
            p = _COLLAPSED_GEOM
            rgn = gdi32.CreateRoundRectRgn(
                sx(p["x"]),                sy(p["y"]),
                sx(p["x"] + p["w"]) + 1,  sy(p["y"] + p["h"]) + 1,
                sr(p["r"] * 2),            sr(p["r"] * 2),
            )
        user32.SetWindowRgn(hwnd, rgn, True)
    except Exception as exc:
        logger.warning(f"_clip_window_to_pill failed: {exc}")

_CAM_W = 148
_CAM_H = 110
_FLUSH_INTERVAL = 0.033  # 30 fps


# ─── Python API exposed to JS ───────────────────────────────────────────────

class _Api:
    def __init__(self, orchestrator: Orchestrator) -> None:
        self._orch = orchestrator
        self._win: Optional[webview.Window] = None
        self._muted = False

    def mute(self) -> None:
        self._muted = self._orch.toggle_mute()
        state_str = "MUTED" if self._muted else "TRACKING"
        self._js(f"updateStateUI('{state_str}')")

    def close_window(self) -> None:
        logger.info("Close requested from UI.")
        self._orch.stop()
        if self._win:
            self._win.destroy()

    def drag(self, dx, dy) -> None:
        if self._win is None:
            return
        try:
            new_x = self._win.x + int(float(dx))
            new_y = self._win.y + int(float(dy))
            self._win.move(new_x, new_y)
        except Exception:
            pass

    def resize_window(self, expanded) -> None:
        """Keep the overlay full-screen and re-clip to active shell geometry.

        Called from JS on every expand/collapse so the visible shape always
        matches detached overlay cards and avoids white edges.
        """
        if self._win is None:
            return
        try:
            self._win.resize(_WIN_W, _WIN_H)
            self._win.move(0, 0)
            # Re-apply the rounded-rect region after every resize.
            # Must happen AFTER resize so the region fits the new dimensions.
            threading.Timer(0.05, lambda: _clip_window_to_pill(bool(expanded))).start()
        except Exception as exc:
            logger.warning(f"resize_window failed: {exc}")

    def _js(self, script: str) -> None:
        if self._win:
            try:
                self._win.evaluate_js(script)
            except Exception:
                pass


# ─── Overlay controller ─────────────────────────────────────────────────────

class ToneSpeechOverlay:
    def __init__(self, orchestrator: Orchestrator) -> None:
        self._orch = orchestrator
        self._status_q: queue.Queue[PipelineStatus] = queue.Queue(maxsize=2)
        self._frame_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._api = _Api(orchestrator)
        self._window: Optional[webview.Window] = None
        self._flush_running = False
        self._tray = None

    def start(self) -> None:
        html_url = _HTML.as_uri()

        self._window = webview.create_window(
            title="ToneSpeech",
            url=html_url,
            width=_WIN_W,
            height=_WIN_H,
            resizable=False,
            frameless=True,
            on_top=True,
            transparent=True,
            # transparent=True handles WebView2 background; no background_color needed
            js_api=self._api,
            text_select=False,
            zoomable=False,
        )
        self._api._win = self._window
        try:
            self._window.move(0, 0)
        except Exception:
            pass

        self._orch.on_status_update = self._cb_status
        self._orch.on_frame = self._cb_frame
        self._window.events.loaded += self._on_loaded

        # Start tray icon
        try:
            from .tray import TrayIcon
            self._tray = TrayIcon(
                on_show_hide=self._toggle_visibility,
                on_toggle_mute=self._tray_mute,
                on_quit=self._tray_quit,
            )
            self._tray.start()
        except Exception as exc:
            logger.info(f"Tray icon not available: {exc}")

        # Enter event loop (blocks)
        webview.start(debug=False)

        # Cleanup
        self._flush_running = False
        self._orch.on_status_update = None
        self._orch.on_frame = None

        if self._tray:
            self._tray.stop()

    def _on_loaded(self) -> None:
        def _deferred():
            time.sleep(0.3)

            # ── WebView2 transparency fix ────────────────────────────────
            # Force the WebView2 default background to transparent.
            # Without this, Edge renders a white background behind the page.
            self._api._js("""
                (function() {
                    document.documentElement.style.background = 'transparent';
                    document.body.style.background = 'transparent';
                })();
            """)

            self._api._js(
                f"""
                (function() {{
                    const root = document.documentElement;
                    root.style.setProperty('--win-w', '{_WIN_W}px');
                    root.style.setProperty('--win-h', '{_WIN_H}px');
                    root.style.setProperty('--layout-x', '{_LAYOUT_X}px');
                    root.style.setProperty('--layout-y', '{_LAYOUT_Y}px');
                    root.style.setProperty('--layout-gap', '{_LAYOUT_GAP}px');
                    root.style.setProperty('--side-w', '{_SIDEBAR_W}px');
                    root.style.setProperty('--main-w', '{_MAIN_W}px');
                    root.style.setProperty('--card-h', '{_CARD_H}px');
                }})();
                """
            )

            # ── Clip window to pill shape (collapsed on launch) ──────────
            # Removes white corners left by WebView2's rectangular background.
            _clip_window_to_pill(expanded=False)

            # Start pipeline
            try:
                self._orch.start(require_asl_model=False)
                logger.info("Pipeline started from overlay.")
            except Exception as exc:
                logger.error(f"Pipeline start failed: {exc}")
                self._api._js(
                    f"document.getElementById('errorStrip').textContent = "
                    f"'Pipeline error: {str(exc)[:60]}';"
                    f"document.getElementById('errorStrip').classList.add('visible');"
                )

            self._flush_running = True
            self._flush_loop()

        threading.Thread(target=_deferred, daemon=True, name="OverlayInit").start()

    # ── Callbacks ────────────────────────────────────────────────────────

    def _cb_status(self, status: PipelineStatus) -> None:
        _drain(self._status_q)
        self._status_q.put_nowait(status)

    def _cb_frame(self, frame: np.ndarray) -> None:
        _drain(self._frame_q)
        self._frame_q.put_nowait(frame)

    # ── Flush loop ───────────────────────────────────────────────────────

    def _flush_loop(self) -> None:
        while self._flush_running:
            try:
                status = self._status_q.get_nowait()
                self._send_status(status)
            except queue.Empty:
                pass

            try:
                frame = self._frame_q.get_nowait()
                self._send_frame(frame)
            except queue.Empty:
                pass

            time.sleep(_FLUSH_INTERVAL)

    def _send_status(self, status: PipelineStatus) -> None:
        payload = json.dumps(_status_to_dict(status), ensure_ascii=True)
        self._api._js(f"updateStatus({payload})")

    def _send_frame(self, frame: np.ndarray) -> None:
        thumb = cv2.resize(frame, (_CAM_W, _CAM_H), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        self._api._js(f"updateCamera('data:image/jpeg;base64,{b64}')")

    # ── Tray integration ─────────────────────────────────────────────────

    _window_visible = True

    def _toggle_visibility(self) -> None:
        if self._window is None:
            return
        try:
            if self._window_visible:
                self._window.hide()
            else:
                self._window.show()
            self._window_visible = not self._window_visible
        except Exception:
            pass

    def _tray_mute(self) -> None:
        muted = self._orch.toggle_mute()
        if self._tray:
            self._tray.update_mute(muted)
        state_str = "MUTED" if muted else "TRACKING"
        self._api._js(f"updateStateUI('{state_str}')")

    def _tray_quit(self) -> None:
        self._orch.stop()
        if self._tray:
            self._tray.stop()
        if self._window:
            self._window.destroy()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _drain(q: queue.Queue) -> None:
    if q.full():
        try:
            q.get_nowait()
        except queue.Empty:
            pass


def _status_to_dict(s: PipelineStatus) -> dict:
    emotion = None
    if s.current_emotion is not None:
        emotion = {
            "label": s.current_emotion.label,
            "intensity": round(s.current_emotion.intensity, 3),
        }
    return {
        "state": s.state.name,
        "emotion": emotion,
        "sentence": s.last_sentence,
        "phraseWords": s.last_phrase_gloss.split() if s.last_phrase_gloss else [],
        "currentWord": s.current_sign_word,
        "handDetected": s.hand_detected,
        "faceDetected": s.face_detected,
        "usingVirtualMic": s.using_virtual_mic,
        "latencyMs": round(s.last_latency_ms, 1),
        "errorMessage": s.error_message,
    }
