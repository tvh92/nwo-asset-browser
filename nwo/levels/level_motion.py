"""Moving models in a level lit per vertex (nwo.levels.vertex_lit): skinned clips and moving instances.

A loader builds a ``Motion`` beside a model's geometry and puts ``packed()`` in it as ``motion``. The vertex shader reads all of
it from one float texture, so a frame costs the processor one clock value however many characters a level has. Four numbers a
texel, in this order:

1. two texels per instance: its clip (first texel, frames, frames a second, the frame it starts at), then its track, alike;
2. for a skinned model four per vertex: position, normal, and eight joints as joint * 512 + weight (weights sum to 256);
3. the clips (per frame and joint three matrix rows) and the tracks (per frame three rows).

Matrices are for column vectors. A track moves the model before its instance matrix. Every clip and track repeats, and goes on where
it was when the level's clock starts again; one of a single frame holds. The model's own buffers keep a still pose, for the lightings that do not read this.
"""
from __future__ import annotations

import ctypes

import numpy as np

from nwo.levels import sway

WIDTH = 4096
JOINTS = 8           # per vertex
PACK = 512
RATE = 30.0          # frames a second of a sampled ``cycle``
MOST_FRAMES = 240
GL_RGBA32F, GL_RGBA, GL_FLOAT, GL_NEAREST = 0x8814, 0x1908, 0x1406, 0x2600
UNIT = 2             # the texture unit
PERIOD = 1024.0      # seconds after which the level's clock starts again (LevelViewport.TIME_PERIOD)
UNIFORMS = ("uMotion", "uMoves", "uJoints", "uClock", "uLaps")
VERTEX = """
uniform sampler2D uMotion; uniform float uClock, uLaps;   // and how often the clock has started again
uniform int uMoves;     // instances with a row, 0 for a model that stands still
uniform int uJoints;    // 0 for a model without a skeleton
vec4 moved(int at) { return texelFetch(uMotion, ivec2(at % 4096, at / 4096), 0); }
void frames(vec4 row, int size, out int a, out int b, out float share) {
    float at = mod(uClock * row.z + row.w + mod(uLaps * mod(1024.0 * row.z, row.y), row.y), row.y);
    int count = int(row.y), i = min(int(at), count - 1);
    share = at - float(i);
    a = int(row.x) + i * size;
    b = int(row.x) + (i + 1 < count ? i + 1 : 0) * size;
}
vec3 carried(int instance, vec3 p) {   // where a track takes a place of the model
    vec4 track = moved(instance * 2 + 1);
    if (track.y <= 0.0) return p;
    int a, b; float share;
    frames(track, 3, a, b, share);
    return vec3(dot(mix(moved(a), moved(b), share), vec4(p, 1.0)), dot(mix(moved(a + 1), moved(b + 1), share), vec4(p, 1.0)),
                dot(mix(moved(a + 2), moved(b + 2), share), vec4(p, 1.0)));
}
void move(int instance, inout vec3 p, inout vec3 n) {
    int a, b; float share;
    vec4 clip = moved(instance * 2), track = moved(instance * 2 + 1);
    if (uJoints > 0) {
        int at = uMoves * 2 + gl_VertexID * 4;
        p = moved(at).xyz; n = moved(at + 1).xyz;
        if (clip.y > 0.0) {
            vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0);
            frames(clip, uJoints * 3, a, b, share);
            vec4 pairs[2]; pairs[0] = moved(at + 2); pairs[1] = moved(at + 3);
            for (int i = 0; i < 8; i++) {
                int pair = int(pairs[i / 4][i % 4]), joint = pair / 512 * 3;
                float weight = float(pair % 512) / 256.0;
                if (weight <= 0.0) break;    // the heaviest come first
                r0 += weight * mix(moved(a + joint), moved(b + joint), share);
                r1 += weight * mix(moved(a + joint + 1), moved(b + joint + 1), share);
                r2 += weight * mix(moved(a + joint + 2), moved(b + joint + 2), share);
            }
            p = vec3(dot(r0, vec4(p, 1.0)), dot(r1, vec4(p, 1.0)), dot(r2, vec4(p, 1.0)));
            n = vec3(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n));
        }
    }
    if (track.y > 0.0) {
        frames(track, 3, a, b, share);
        vec4 r0 = mix(moved(a), moved(b), share), r1 = mix(moved(a + 1), moved(b + 1), share), r2 = mix(moved(a + 2), moved(b + 2), share);
        p = vec3(dot(r0, vec4(p, 1.0)), dot(r1, vec4(p, 1.0)), dot(r2, vec4(p, 1.0)));
        n = vec3(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n));
    }
}
"""
PICK_VERTEX = "#version 130\nin vec4 aInst0; in vec4 aInst1; in vec4 aInst2; in vec4 aInst3;\nout vec2 vUV;\n" + VERTEX + sway.VERTEX + """
void main() {
    vec3 p = gl_Vertex.xyz, n = gl_Normal;
    if (uMoves > 0) move(int(aInst0.w + 0.5), p, n);
    p = swayed(p.x * aInst0.xyz + p.y * aInst1.xyz + p.z * aInst2.xyz + aInst3.xyz, aInst3);
    vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ModelViewProjectionMatrix * vec4(p, 1.0);
}
"""
PICK_FRAGMENT = """
#version 130
uniform vec3 uPickColour; uniform sampler2D uTexC; uniform float uPickCut;
in vec2 vUV;
void main() {
    if (uPickCut > 0.0 && texture(uTexC, vUV).a < uPickCut) discard;
    gl_FragColor = vec4(uPickColour, 1.0);
}
"""


def cycle(place, seconds):
    """(matrices (F, 3, 4), frames a second) of a movement that repeats after ``seconds``. ``place``: time -> its matrix."""
    count = int(np.clip(round(seconds * RATE), 2, MOST_FRAMES))
    return np.stack([place(seconds * i / count) for i in range(count)]), count / seconds


class Motion:
    """The movement of one model's instances. ``part``: dict(positions, normals, joints, weights) in the bind pose, joints None
    for a model without a skeleton."""

    def __init__(self, part, instances, joints=0):
        self.part, self.joints = part, joints if part.get('joints') is not None else 0
        self.rows, self.blocks = np.zeros((instances, 2, 4), np.float32), []
        self.at = 2 * instances + (4 * len(part['positions']) if self.joints else 0)
        self.boxes = []
        self.clips = {}

    def _put(self, matrices):
        at = self.at
        self.blocks.append(np.asarray(matrices, np.float32).reshape(-1, 4))
        self.at += len(self.blocks[-1])
        return at, len(matrices)

    def clip(self, key, matrices, rate, bounded=True):
        """Keep a clip: (F, J, 3, 4) joint matrices from the bind pose. ``bounded``: its poses count for ``bounds``."""
        if self.joints != matrices.shape[1]:
            raise ValueError(f'a clip of {matrices.shape[1]} joints on a skeleton of {self.joints}')
        self.clips[key] = (*self._put(matrices), rate, matrices)
        if bounded:
            self.boxes.append(self._box(matrices))

    def play(self, instance, key, share=0.0):
        """Let an instance play a kept clip, from ``share`` of its length on."""
        at, count, rate, _matrices = self.clips[key]
        self.rows[instance, 0] = at, count, rate, share * count

    def speed(self, instance, factor):
        self.rows[instance, 0, 2] *= factor

    def track(self, instances, matrices, rate, phase=0.0):
        """Move instances along (F, 3, 4) matrices, in the model's own space."""
        self.rows[instances, 1] = (*self._put(matrices), rate, phase)
        self.boxes.append(('track', np.asarray(matrices)))

    def track_all(self, matrices, rate, phases):
        """Move every instance along the same matrices, each from its own first key."""
        self.track(slice(None), matrices, rate)
        self.rows[:, 1, 3] = phases

    def _box(self, matrices):
        """Corners around every pose: each joint's vertices stay in a ball around where the joint takes their middle."""
        part, low, high = self.part, [], []
        for joint in np.unique(part['joints'][part['weights'] > 0]):
            own = part['positions'][((part['joints'] == joint) & (part['weights'] > 0)).any(axis=1)]
            middle = (own.min(axis=0) + own.max(axis=0)) / 2
            m = matrices[:, joint]
            centre = m[:, :, :3] @ middle + m[:, :, 3]
            radius = np.linalg.norm(own - middle, axis=1).max() * np.linalg.norm(m[:, :, :3], ord=2, axis=(1, 2))[:, None]
            low.append((centre - radius).min(axis=0)), high.append((centre + radius).max(axis=0))
        return np.min(low, axis=0), np.max(high, axis=0)

    def posed(self, key):
        """(positions, normals) of the model in the first frame of a kept clip."""
        part, skin = self.part, self.clips[key][3][0]
        blend = np.einsum('vk,vkij->vij', part['weights'] / 256.0, skin[part['joints']])
        return (np.einsum('vij,vj->vi', blend[:, :, :3], part['positions']) + blend[:, :, 3],
                np.einsum('vij,vj->vi', blend[:, :, :3], part['normals']))

    def bounds(self):
        """The (low, high) corners of everywhere the model gets to, before the instance matrices."""
        low, high = self.part['positions'].min(axis=0), self.part['positions'].max(axis=0)
        for box in self.boxes:
            if not isinstance(box[0], str):
                low, high = np.minimum(low, box[0]), np.maximum(high, box[1])
        corners = np.array([[x, y, z, 1] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        for box in self.boxes:
            if isinstance(box[0], str):
                reached = np.einsum('fij,cj->fci', box[1], corners).reshape(-1, 3)
                low, high = np.minimum(low, reached.min(axis=0)), np.maximum(high, reached.max(axis=0))
        return low, high

    def packed(self):
        """dict(texels (N, 4), instances, joints) for the geometry's ``motion``."""
        blocks = [self.rows.reshape(-1, 4)]
        if self.joints:
            part, count = self.part, len(self.part['positions'])
            joints, weights = (np.zeros((count, JOINTS), np.int64) for _ in range(2))
            order = np.argsort(-part['weights'], axis=1, kind='stable')
            if (np.take_along_axis(part['weights'], order, 1)[:, JOINTS:] > 0).any():
                raise ValueError(f'a vertex hangs on more than {JOINTS} joints')
            order = order[:, :JOINTS]
            joints[:, :order.shape[1]] = np.take_along_axis(part['joints'], order, 1)
            weights[:, :order.shape[1]] = np.rint(np.take_along_axis(part['weights'], order, 1))
            pairs = joints * PACK + weights
            pad = np.zeros((count, 1))
            blocks.append(np.concatenate([part['positions'], pad, part['normals'], pad, pairs], axis=1).reshape(-1, 4))
        return dict(texels=np.concatenate([np.asarray(b, np.float32) for b in blocks + self.blocks]), instances=len(self.rows),
                    joints=self.joints)


# -- drawing --------------------------------------------------------------------------------------------------------

def upload(view, motion):
    """dict(texture, instances, joints) of a packed motion."""
    gl, name, texels = view._gl, ctypes.c_uint(0), motion['texels']
    height = max(1, -(-len(texels) // WIDTH))
    data = np.zeros((height * WIDTH, 4), np.float32)
    data[:len(texels)] = texels
    gl.glGetError()
    gl.glGenTextures(1, ctypes.byref(name))
    gl.glBindTexture(view.GL_TEXTURE_2D, name.value)
    for parameter in (view.GL_TEXTURE_MIN_FILTER, view.GL_TEXTURE_MAG_FILTER):
        gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, GL_NEAREST)
    gl.glTexImage2D(view.GL_TEXTURE_2D, 0, GL_RGBA32F, WIDTH, height, 0, GL_RGBA, GL_FLOAT, data.ctypes.data_as(ctypes.c_void_p))
    failed = gl.glGetError()
    gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    if failed:
        gl.glDeleteTextures(1, ctypes.byref(name))
        raise ValueError(f'the driver rejects a {WIDTH} x {height} motion texture')
    return dict(texture=name.value, instances=motion['instances'], joints=motion['joints'], tracks=_tracks(texels, motion['instances']))


def _tracks(texels, instances):
    """{instance: (matrices (F, 3, 4), frames a second, phase)}: the tracks again, for what is ordered on this side."""
    kept, found = {}, {}
    for i, (at, count, rate, phase) in enumerate(texels[1:2 * instances:2].tolist()):
        if count:
            at, count = int(at), int(count)
            if at not in kept:
                kept[at] = texels[at:at + 3 * count].reshape(-1, 3, 4).copy()
            found[i] = kept[at], rate, phase
    return found


def moment(view):
    """(the level's clock, how often it has started again since the level was opened)."""
    from nwo.levels.vertex_lit import sky_seconds
    laps, clock = divmod(sky_seconds(view, view.__dict__.setdefault("_motion_clock", dict(seen=0.0, laps=0))), PERIOD)
    return clock, laps


def track_matrix(motion, instance, clock, laps=0):
    """(3, 4): where a track has an instance, in the model's own space, as the shader's ``move`` mixes it; None without one."""
    track = motion['tracks'].get(instance) if motion else None
    if track is None:
        return None
    matrices, rate, phase = track
    at = (clock * rate + phase + laps * (PERIOD * rate % len(matrices))) % len(matrices)
    first = min(int(at), len(matrices) - 1)
    return matrices[first] + (matrices[(first + 1) % len(matrices)] - matrices[first]) * (at - first)


def bind(view, u, model):
    """Hand the bound program a model's movement at the level's clock."""
    gl, sh, motion = view._gl, view._shading, model.get('motion')
    sh.glUniform1i(u["uMoves"], motion['instances'] if motion else 0)
    if "uSway" in u:
        sway.bind(view, u, model)
    if motion:
        sh.glUniform1i(u["uJoints"], motion['joints'])
        clock, laps = moment(view)
        sh.glUniform1f(u["uClock"], clock)
        sh.glUniform1f(u["uLaps"], laps)
        sh.glActiveTexture(view.GL_TEXTURE0 + UNIT)
        gl.glBindTexture(view.GL_TEXTURE_2D, motion['texture'])
        sh.glActiveTexture(view.GL_TEXTURE0)


def moves(view):
    return view.vertex_lit() and any(model.get('motion') or sway.sways(view, model) for model in view._models.values())


def pick_program(view):
    """The click-to-identify program that sees models where their motion has them."""
    from nwo.viewer.shading import INSTANCE_ATTRIBUTES
    sh = view._shading
    if "pick_moving" not in sh.programs:
        names = {name: at for name, at in INSTANCE_ATTRIBUTES.items() if name.startswith("aInst")}
        sh.programs["pick_moving"] = sh._link(PICK_VERTEX, PICK_FRAGMENT, names, ("uPickColour", "uTexC", "uPickCut", *UNIFORMS, *sway.UNIFORMS))
    program, u = sh.programs["pick_moving"]
    sh.glUseProgram(program)
    sh.glUniform1i(u["uMotion"], UNIT)
    return program, u
