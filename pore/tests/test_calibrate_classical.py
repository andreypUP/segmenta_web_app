import numpy as np

import calibrate_classical


def test_detect_bar_px_no_banner_returns_none():
    """An image with no dark bottom banner (e.g. a white-framed publication figure) must
    NOT crash morphologyEx on an empty band — it returns None (uncalibrated) gracefully."""
    gray = np.full((200, 300), 200, np.uint8)   # uniformly bright: find_band_top -> H, empty band
    assert calibrate_classical.detect_bar_px(gray) is None


def test_detect_bar_px_finds_bar_in_banner():
    """Sanity: a dark banner with a white bar is still measured (regression guard). The bar
    is a minority of each banner row's width, so the banner rows keep a dark median (as in a
    real SEM info strip) and find_band_top captures the whole banner including the bar."""
    gray = np.full((200, 300), 90, np.uint8)    # grey sample
    gray[160:, :] = 0                            # black info banner at the bottom (40 rows)
    gray[176:184, 40:140] = 255                  # a 100px white scale bar inside it
    assert calibrate_classical.detect_bar_px(gray) == 100
