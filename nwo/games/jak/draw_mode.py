"""The 32-bit draw mode every FR3 draw carries: how its surface blends, tests alpha and depth, and samples its texture.

Follows ``DrawMode`` in OpenGOAL's common/dma/gs.h (ISC, Copyright (c) 2020-2026 OpenGOAL Team). This only names the bits. What
OpenGL state they become is in game/graphics/opengl_renderer/background/background_common.cpp.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache

NONE = 0xFFFFFFFF   # the value of a mode that was never set


class Blend(IntEnum):
    """(A - B) * C + D over source, destination, zero and a fixed factor, in the PS2's order of A, B, C, D."""
    DISABLED = 0
    SRC_DST_SRC_DST = 1    # ordinary alpha blending
    SRC_0_SRC_DST = 2      # additive, by the source's alpha
    SRC_0_FIX_DST = 3      # additive, the factor 1
    SRC_DST_FIX_DST = 4    # half and half
    ZERO_SRC_SRC_DST = 5   # subtractive, by the source's alpha
    SRC_SRC_SRC_SRC = 6    # the source as it is: no blending
    SRC_0_DST_DST = 7      # additive, by the destination's alpha: the environment maps


class AlphaTest(IntEnum):
    NEVER = 0
    ALWAYS = 1
    GEQUAL = 2


class AlphaFail(IntEnum):
    """What a pixel that fails the alpha test still writes."""
    KEEP = 0       # nothing
    FB_ONLY = 1    # its colour, not its depth
    ZB_ONLY = 2
    RGB_ONLY = 3


class DepthTest(IntEnum):
    NEVER = 0
    ALWAYS = 1
    GEQUAL = 2     # nearer is larger on the PS2
    GREATER = 3


@dataclass(frozen=True)
class DrawMode:
    value: int
    depth_write: bool
    depth_test: DepthTest
    depth_enabled: bool
    clamp_s: bool
    clamp_t: bool
    filtered: bool
    texture_alpha: bool      # TCC: the texture's alpha counts
    alpha_test: AlphaTest
    alpha_test_enabled: bool
    alpha_ref: int           # 128 is opaque
    alpha_fail: AlphaFail
    blend: Blend
    blend_enabled: bool
    decal: bool              # the vertex colour does not count
    fog: bool


@lru_cache(maxsize=4096)
def decode(value: int) -> DrawMode | None:
    """The fields of a mode; None for one that was never set."""
    if value == NONE:
        return None

    def bit(at):
        return bool(value >> at & 1)
    test = value >> 16 & 3
    if not bit(18):
        test = AlphaTest.ALWAYS   # unset bits stay 1, so without the test (the environment maps) this field means nothing
    elif test > AlphaTest.GEQUAL:
        raise ValueError(f'draw mode 0x{value:08X} has the unknown alpha test {test}')
    # OpenGOAL's own getter for bit 7 (get_tcc_enable) reads bit 6 instead; it only prints the result.
    return DrawMode(value=value, depth_write=bit(0), depth_test=DepthTest(value >> 1 & 3), depth_enabled=bit(19), clamp_s=bit(5),
                    clamp_t=bit(23), filtered=bit(6), texture_alpha=bit(7), alpha_test=AlphaTest(test), alpha_test_enabled=bit(18),
                    alpha_ref=value >> 8 & 0xFF, alpha_fail=AlphaFail(value >> 21 & 3), blend=Blend(value >> 24 & 7),
                    blend_enabled=bit(20), decal=not bit(28), fog=bit(29))
