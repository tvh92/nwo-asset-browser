"""Beam quads of Rift Apart visual effects: flames, sparks and goo strings stretched along their particle's tail
(docs/rift-apart.md, Effects in the viewer).

A quad node whose Quad Style (byte +0x17D) is kBeam has no facing: the facing switch (0x14139E020) returns early for it
and the engine's particle vertex program (instructions 539 to 599) lays the quad along the tail, turning only its width to
the view. A MultiQuads particle's tail is tracked by nwo.games.rcra.particles; a SingleQuad's is SINGLE_TAIL: 0x1413956A0
spawns it as (1, 0, 0) and the node update (0x141393AE0) holds its length to 1.
"""
import numpy as np

BEAM_CODE = 3.0   # rcra_glsl.BILLBOARD_VERTEX's facing code: the width across the tail turns to the eye
SINGLE_TAIL = (1.0, 0.0, 0.0)


def beam_mesh(quads):
    """An effect-space mesh of beam quads, each dict(centre, tail, scale (the node's), size (the particle's), pivot (node
    +0x5C and +0x60), angle), placed as the vertex program does:

    centre + tail x (pivot x + corner x) x width + normalize(V x tail) x (pivot y + corner y) x height

    with corners at +/-0.5, V toward the eye, width = scale y x |size x| and height = scale x x |size y|. The first two
    terms are the stored positions (V x tail is the same all along the tail) and the tangents hold the tail's direction.
    ``billboard`` is (offset along V x tail, the texture's turn as cosine and sine, BEAM_CODE). The angle turns the
    texture, not the quad, and a negative size mirrors it. The program's texture row runs from 0 at corner y +0.5 to 1 at
    -0.5 (0x70324428's instructions 535 to 536 and 583 to 587); uv0 holds it in the decoder's flipped-V form. A particle that has not moved has no tail and no area."""
    positions, tangents, offsets, triangles, uvs, signs = [], [], [], [], [], []
    for n, quad in enumerate(quads):
        centre, tail = np.asarray(quad['centre'], np.float64), np.asarray(quad['tail'], np.float64)
        length = float(np.linalg.norm(tail))
        width, height = quad['scale'][1] * abs(quad['size'][0]), quad['scale'][0] * abs(quad['size'][1])
        mirror_x, mirror_y = (-1.0 if s < 0 else 1.0 for s in quad['size'][:2])
        c, s = np.cos(quad['angle']), np.sin(quad['angle'])
        for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            positions.append(centre + tail * (quad['pivot'][0] + x) * width)
            tangents.append(tail / length if length > 0 else (1.0, 0.0, 0.0))
            offsets.append(((quad['pivot'][1] + y) * height if length > 0 else 0.0, c * mirror_x, s * mirror_y, BEAM_CODE))
            u, v = x * mirror_x, -y * mirror_y
            uvs.append((c * u - s * v + 0.5, 0.5 - s * u - c * v))
            signs.append(mirror_x * mirror_y)
        triangles += [(4 * n, 4 * n + 1, 4 * n + 2), (4 * n, 4 * n + 2, 4 * n + 3)]
    count = len(positions)
    return dict(positions=np.asarray(positions, np.float64).reshape(-1, 3), normals=np.tile([0.0, 0.0, 1.0], (count, 1)),
                tangents=np.asarray(tangents, np.float64).reshape(-1, 3), tangent_signs=np.asarray(signs),
                tangent_w=np.asarray(signs), uv0=np.asarray(uvs, np.float64), uv1=None, colors=None,
                triangles=np.asarray(triangles, np.int64), flags=0, skin_batch_count=0, mesh_id='effect',
                vertex_count=count, index_count=3 * len(triangles), billboard=np.asarray(offsets, np.float64))


def facing_size(mesh):
    """The longest side of a view-facing effect mesh's quads, whichever way they turn (a beam's length is in its positions,
    any other quad's sides are in its offsets)."""
    offsets = np.asarray(mesh['billboard'], np.float64)
    if offsets[0, 3] != BEAM_CODE:
        return 2.0 * float(np.abs(offsets[:, :3]).max())
    corners = np.asarray(mesh['positions'], np.float64).reshape(-1, 4, 3)
    across = np.abs(offsets[3::4, 0] - offsets[0::4, 0])
    return float(max(across.max(), np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).max()))
