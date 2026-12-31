"""The stored light of a Jak and Daxter level that changes while it is shown (``nwo.games.jak.live_light``), for ``vertex_lit``.

The texture of a model's rows then holds numbers of colours, and a second one those colours, which are mixed anew when their weights change.
"""
from __future__ import annotations

import numpy as np

from nwo.levels.vertex_lit import ROW_WIDTH, _pixels


def _rows(colours):
    out = np.zeros((-(-len(colours) // ROW_WIDTH) * ROW_WIDTH, 4), np.uint8)
    out[:len(colours)] = colours
    return out.reshape(-1, ROW_WIDTH, 4)


def numbers(mix):
    """(1, vertices, 4) bytes: the number of each vertex's colour, the lowest byte first."""
    return mix.index.astype('<u4').view(np.uint8).reshape(1, -1, 4)


def refresh(view, drawn):
    """Mix the colours of the models in rows of the draw list for the clock and the camera; the context is current."""
    from nwo.levels.jak_ocean import native_eye, replace_pixels
    lights = (view.world or {}).get("live_light")
    if lights is None:
        return
    near, eye, seconds = lights if isinstance(lights, list) else [lights], native_eye(view), view.game_time()      # a list in the one world
    weights_of = {id(light): light.weights(eye, seconds) for light in near}
    held = view.world.setdefault("pools_drawn", {})      # freed with the pools' textures
    for rows in {id(model): model["rows"] for _key, model, _span, _instances in drawn if (model.get("rows") or {}).get("mix")}.values():
        light = rows["mix"].light
        weights = weights_of.get(id(light))
        if weights is None and "weights" not in rows:       # far off: once
            weights = light.weights(eye, seconds)
        if weights is None or rows.get("weights") == weights:
            continue
        pixels = _rows(rows["mix"].colours(weights))
        if "palette" not in rows:
            rows["palette"] = held["palette", rows["texture"]] = _pixels(view, ROW_WIDTH, len(pixels), pixels.tobytes())
        else:
            view._gl.glBindTexture(view.GL_TEXTURE_2D, rows["palette"])
            replace_pixels(view, pixels)
            view._gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        rows["weights"] = weights
