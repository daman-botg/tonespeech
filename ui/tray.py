"""
ToneSpeech — System Tray Icon

Creates a Windows system tray icon with a right-click context menu.
Runs pystray on a daemon thread so it doesn't block the main event loop.

Menu items:
  Show / Hide      — toggle overlay window visibility
  Mute / Unmute    — toggle pipeline mute (checkmark indicates muted state)
  ───────────────
  Quit ToneSpeech  — stop pipeline and exit

The icon is a waveform graphic generated from PIL (no external image files needed).

Usage:
    tray = TrayIcon(
        on_show_hide=lambda: ...,
        on_toggle_mute=lambda: ...,
        on_quit=lambda: ...,
    )
    tray.start()   # non-blocking, runs on daemon thread
    ...
    tray.stop()    # call on app exit
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def _make_icon_image():
    """
    Generate a 64×64 RGBA tray icon programmatically (waveform bars).
    Uses PIL (Pillow) if available, which is already in requirements.txt.

    Returns a PIL Image or None if PIL is unavailable.
    """
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Six indigo waveform bars representing audio/speech
        # Each bar is defined as (x, top_y, bottom_y) for symmetric appearance
        bars = [
            (4,  26, 38),   # short bar
            (14, 20, 44),   # medium bar
            (24, 12, 52),   # tall bar (peak)
            (34, 18, 46),   # medium-tall bar
            (44, 24, 40),   # short-medium bar
            (54, 28, 36),   # very short bar
        ]

        # Gradient-ish indigo colors (lighter to darker) for visual depth
        colors = [
            (99,  102, 241, 200),   # light indigo
            (129, 140, 248, 220),   # lighter indigo
            (99,  102, 241, 255),   # full indigo
            (129, 140, 248, 240),   # lighter indigo
            (99,  102, 241, 210),   # light indigo
            (129, 140, 248, 190),   # lighter indigo
        ]

        # Draw each bar with rounded corners
        for (x, top, bot), color in zip(bars, colors):
            draw.rounded_rectangle([x, top, x + 7, bot], radius=3, fill=color)

        return img

    except ImportError:
        # Fallback: return a minimal 1×1 transparent image if PIL is absent
        try:
            from PIL import Image
            return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        except ImportError:
            return None


class TrayIcon:
    """
    System tray icon for ToneSpeech.

    Runs pystray on a daemon background thread, allowing the main thread
    to continue running the pywebview event loop. Menu callbacks are executed
    on the pystray thread but can safely call pywebview methods (which are
    thread-safe via the JS bridge).

    Attributes:
        _muted (bool): Current mute state (used to update menu checkmark)
        _icon (pystray.Icon): The system tray icon instance
    """

    def __init__(
        self,
        on_show_hide: Callable[[], None],
        on_toggle_mute: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        """
        Initialize the tray icon with callback functions.

        Args:
            on_show_hide: Called when user clicks "Show / Hide Overlay"
            on_toggle_mute: Called when user clicks "Mute" (updates mute state)
            on_quit: Called when user clicks "Quit ToneSpeech"
        """
        self._on_show_hide   = on_show_hide
        self._on_toggle_mute = on_toggle_mute
        self._on_quit        = on_quit
        self._icon           = None
        self._muted          = False

    def start(self) -> None:
        """
        Start the tray icon on a daemon background thread.
        Non-blocking — returns immediately.
        """
        try:
            import pystray
        except ImportError:
            logger.warning(
                "pystray not installed — system tray icon disabled. "
                "Install with: pip install pystray"
            )
            return

        # Generate the icon image
        icon_image = _make_icon_image()
        if icon_image is None:
            logger.warning("Could not create tray icon image — tray disabled.")
            return

        # Define a checker function for the "Mute" menu item
        def _is_muted(item):
            return self._muted

        # Build the context menu
        menu = pystray.Menu(
            pystray.MenuItem("Show / Hide Overlay", self._on_show_hide_click),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Mute",
                self._on_mute_click,
                checked=_is_muted,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit ToneSpeech", self._on_quit_click),
        )

        # Create the icon instance
        self._icon = pystray.Icon(
            name="ToneSpeech",
            icon=icon_image,
            title="ToneSpeech",
            menu=menu,
        )

        # Start the icon on a daemon thread
        # This blocks on pystray.Icon.run(), which drives the system tray loop
        threading.Thread(
            target=self._icon.run,
            daemon=True,
            name="TrayIconThread",
        ).start()

        logger.info("System tray icon started.")

    def stop(self) -> None:
        """
        Stop the tray icon and release system resources.
        Safe to call even if the icon was never started.
        """
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception as exc:
                logger.debug(f"Tray stop error: {exc}")

    def update_mute(self, muted: bool) -> None:
        """
        Update the mute state and refresh the menu checkmark.

        Args:
            muted (bool): True if muted, False if active
        """
        self._muted = muted
        if self._icon is not None:
            try:
                self._icon.update_menu()
            except Exception as exc:
                logger.debug(f"Tray menu update error: {exc}")

    # ─── Private click handlers ────────────────────────────────────────────────

    def _on_show_hide_click(self, icon, item) -> None:
        """Menu callback: Show / Hide Overlay"""
        self._on_show_hide()

    def _on_mute_click(self, icon, item) -> None:
        """Menu callback: Mute / Unmute"""
        self._on_toggle_mute()

    def _on_quit_click(self, icon, item) -> None:
        """Menu callback: Quit ToneSpeech"""
        self._on_quit()
