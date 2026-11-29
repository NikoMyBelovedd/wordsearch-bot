"""iOS's own "App Store card" over an ad (StoreKit's SKOverlay).

Many ad networks end a video or playable ad with, or play it under, this card at the
bottom of the screen: a dark rounded box with the app's icon, "App Store", the app's
name and a flat gray capsule "Get" on its right. While it is up an ad is playing: the
bot must not tap anywhere (any tap on the ad opens the App Store) and waits for the
ad's own close X or the normal unknown-screen timeout.

No fixed coordinates: everything is measured on the frame at iOS point size (375 wide
whatever the phone), so it holds from the SE to the Pro Max. The Get capsule is found
(flat mid-gray, capsule shaped, in the right half of the lower part of the screen) and
the card must be darker than it on the capsule's left.
"""

from __future__ import annotations

import cv2
import numpy as np

NORM_W = 375
# The card sits at the bottom (fraction of the height; an alert's gray buttons are
# mid-screen).
LOWER_FROM = 0.7
PILL_GRAY = (105, 185)  # the Get capsule's flat gray (0-255), any ad's dim or bright card
PILL_CHROMA = 16  # max - min channel: a gray, not the blue "GET" bubble
PILL_W = (0.13, 0.30)  # x frame width
PILL_ASPECT = (1.8, 3.8)  # width / height
PILL_FILL = 0.55  # of its box (the white "Get" text and rounded corners are not gray)
CARD_DARKER = 30  # the card's left of the capsule is this much darker than the capsule


def find_card(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """The Get capsule's box (x0, y0, x1, y1) in img pixels when an App Store card is
    on screen, else None."""
    h, w = img.shape[:2]
    if w < 100 or h < 100:
        return None
    scale = NORM_W / w
    small = cv2.resize(img, (NORM_W, round(h * scale)), interpolation=cv2.INTER_AREA)
    sh = small.shape[0]
    y0 = int(sh * LOWER_FROM)
    low = small[y0:]
    chroma = low.max(axis=2).astype(np.int16) - low.min(axis=2)
    value = low.mean(axis=2)
    mask = ((chroma <= PILL_CHROMA) & (value >= PILL_GRAY[0]) & (value <= PILL_GRAY[1])).astype(
        np.uint8
    )
    # the white text splits the capsule: close it
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if bw == 0 or bh == 0:
            continue
        if not PILL_W[0] * NORM_W <= bw <= PILL_W[1] * NORM_W or x + bw / 2 < NORM_W * 0.6:
            continue
        if not PILL_ASPECT[0] <= bw / bh <= PILL_ASPECT[1] or area / (bw * bh) < PILL_FILL:
            continue
        gray = float(value[y : y + bh, x : x + bw][labels[y : y + bh, x : x + bw] == i].mean())
        # the card, left of the capsule (past the app icon), is a darker box
        left = value[y : y + bh, int(NORM_W * 0.30) : max(x - 6, int(NORM_W * 0.31))]
        if left.size == 0 or gray - float(np.median(left)) < CARD_DARKER:
            continue
        inv = 1 / scale
        return (
            round(x * inv),
            round((y + y0) * inv),
            round((x + bw) * inv),
            round((y + y0 + bh) * inv),
        )
    return None
