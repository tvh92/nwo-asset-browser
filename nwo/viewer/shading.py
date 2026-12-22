"""GLSL program for the preview: GPU skinning plus the game's opaque BRDF.

Runs on the viewport's legacy (compatibility) WGL context with GLSL 1.20, so
the existing fixed-function matrix stack still drives the camera.

Shading follows the game's deferred BRDF (nwo.pipeline.game_shader; docs/shading.md):
diffuse = _c; specular = GGX with Schlick Fresnel, F0 = _g.rgb,
F90 = saturate(60 * F0), GGX alpha = 2^(-5.5 * gloss) (gloss = _g.a);
diffuse and specular are added; self-lit = _c.rgb * _c.a * K. Graphs whose
decoded writers differ (grey _g, _g.B self-lit, spec/gloss scales, the Blarg
saucer colour pick) are set per material from texture_preview.GRAPH_RULES. Normals use
_n as an RG tangent map without a green flip (the Blender builder's
convention), with the tangent frame taken from screen-space UV derivatives.
Lighting is either the fixed viewer rig (key, fill, sky/ground ambient) or the shared review
HDRI as pre-blurred maps (nwo/viewer/environment.py), with an ACES fit or Khronos PBR Neutral
tonemap (LIGHTING below): viewing aids, not the game's lighting.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import struct
from nwo.levels.scene_effects import HELPERS as SCENE_HELPERS, SCENE_UNIFORMS

ENVIRONMENT_TEXTURE_UNIT = 6   # shared review HDRI: prefiltered radiance bands (environment.py)
GRADE_TEXTURE_UNIT = 18        # captured display table (tone curve + colour grade; nwo/levels/display.py); unit 16, 17 are the scene AO/shadow maps
# Viewer lighting shared by FRAGMENT and GLASS_FRAGMENT. uLighting 0 is the fixed viewer rig: key and
# fill lights plus a sky/ground hemisphere, in rig space; uLightFrame maps rig space to view space
# (identity: the rig turns with the camera; the level viewer fixes it to the world). uLighting 1 is
# the shared review HDRI in Blender world space (uViewToWorld): its sun as the key light (uSun*),
# diffuse from 9 irradiance SH coefficients of the rest, specular from GGX-prefiltered bands and
# Karis' analytic environment BRDF. All carry the world strength. The rig's diffuse keeps its
# historical factor 2 (diffuseScale); the HDRI's is physical (albedo x E / pi). display() applies exposure and the tonemap: 0 the ACES fit, 1 Khronos PBR
# Neutral with the sRGB transfer function (the view transform of the Blender review renders), 2 the captured game chain,
# 3 Rift Apart's decoded ACES lookup; 4 returns the scene-linear colour unchanged, for the model viewer's float scene target (HDR_RESOLVE_FRAGMENT tonemaps it).
LIGHTING = """
uniform int uLighting; uniform bool uLightingEnabled; uniform mat3 uLightFrame; uniform mat3 uViewToWorld;
uniform vec3 uSH[9]; uniform sampler2D uEnvTex; uniform vec3 uSunDir; uniform vec3 uSunColour;
uniform int uTonemap; uniform float uExposure;
uniform sampler2D uGradeTex;   // captured display table (nwo/levels/display.py): colour grade rows 0-31, tone curve row 32
vec3 rigKey() { return uLighting == 1 ? uSunDir * uViewToWorld : uLightFrame * normalize(vec3(-0.45, 0.65, 0.62)); }
vec3 rigFill() { return uLightFrame * normalize(vec3(0.7, 0.1, 0.4)); }
vec3 keyColour() { return !uLightingEnabled ? vec3(0.0) : (uLighting == 1 ? uSunColour : vec3(2.6, 2.5, 2.35)); }
float diffuseScale() { return uLighting == 1 ? 1.0 : 2.0; }
vec3 fillColour() { return !uLightingEnabled || uLighting == 1 ? vec3(0.0) : vec3(0.55, 0.6, 0.7); }
vec3 irradiance(vec3 n) {
    return max(uSH[0] * 0.282095 + uSH[1] * (0.488603 * n.y) + uSH[2] * (0.488603 * n.z) + uSH[3] * (0.488603 * n.x)
        + uSH[4] * (1.092548 * n.x * n.y) + uSH[5] * (1.092548 * n.y * n.z) + uSH[6] * (0.315392 * (3.0 * n.z * n.z - 1.0))
        + uSH[7] * (1.092548 * n.x * n.z) + uSH[8] * (0.546274 * (n.x * n.x - n.y * n.y)), 0.0);
}
#ifdef RC_SCENE_EFFECTS
// Lightgrid indirect light of the Level atmosphere lighting (nwo/levels/lightgrid.py is the CPU reference and
// documents the layout). Eight cells around the fragment, weighted by trilinear * validity, each lerp(B, A, 0.5 +
// 0.5 d.n) + S (0.5 + 0.5 n.y) C; `cover` is how much of the sample lies on existing valid cells, and ambientLight
// fades to the single-probe SH ambient as it falls. The position and normal go to the game's native Y-up frame.
uniform bool uGridOn; uniform sampler3D uGridTable; uniform sampler3D uGridColour; uniform sampler3D uGridDirQ;
uniform mat4 uGridFromView; uniform vec2 uGridParams; uniform vec3 uGridInvSize;   // params: sky-term scale S, grid-to-ambient scale
const float GRID_COVER_GAIN = 4.0;
vec3 gridAmbient(vec3 Nv, out float cover) {
    vec3 P = (uGridFromView * vec4(vPos, 1.0)).xyz;
    vec3 n = normalize(mat3(uGridFromView) * Nv);
    vec3 s = P - 0.5, base = floor(s), f = s - base;
    vec3 acc = vec3(0.0); float total = 0.0, valid = 0.0;
    for (int i = 0; i < 8; i++) {
        vec3 b = vec3(mod(float(i), 2.0), mod(floor(float(i) * 0.5), 2.0), floor(float(i) * 0.25));
        vec3 cell = base + b, tw = mix(1.0 - f, f, b);
        float tri = tw.x * tw.y * tw.z;
        vec3 tile = floor(cell / 16.0);
        vec4 e = texture3D(uGridTable, (mod(tile, 64.0) + 0.5) / 64.0);
        if (e.a > 0.5) {
            vec3 c = e.rgb * 16.0 + (cell - tile * 16.0);
            vec2 yz = (c.yz + 0.5) * uGridInvSize.yz;
            vec4 dd = texture3D(uGridDirQ, vec3((c.x * 2.0 + 0.5) * uGridInvSize.x * 0.5, yz));
            vec4 qw = texture3D(uGridDirQ, vec3((c.x * 2.0 + 1.5) * uGridInvSize.x * 0.5, yz));
            vec3 o = s - cell;
            float v = clamp(8.0 * dot(qw.xyz - 0.5, o) + 16.0 * qw.w - 7.0, 0.0, 1.0);
            float w = max(3.814697265625e-06, tri * v);
            float x3 = uGridInvSize.x / 3.0;
            vec3 A = texture3D(uGridColour, vec3((c.x * 3.0 + 0.5) * x3, yz)).rgb;
            vec3 B = texture3D(uGridColour, vec3((c.x * 3.0 + 1.5) * x3, yz)).rgb;
            vec3 C = texture3D(uGridColour, vec3((c.x * 3.0 + 2.5) * x3, yz)).rgb;
            vec3 d = dd.xyz * 2.0 - 1.0;
            acc += w * (mix(B, A, 0.5 + 0.5 * dot(n, d)) + uGridParams.x * (0.5 + 0.5 * n.y) * C);
            total += w; valid += tri * v;
        }
    }
    cover = clamp(valid * GRID_COVER_GAIN, 0.0, 1.0);
    return total > 0.0 ? acc / total : vec3(0.0);
}
#endif
// Diffuse is albedo * (lights + ambient) / PI * diffuseScale().
vec3 ambientLight(vec3 N) {
    if (!uLightingEnabled) return vec3(0.0);
    if (uLighting == 1) {
#ifdef RC_SCENE_EFFECTS
        if (uGridOn) {
            float cover; vec3 g = gridAmbient(N, cover);
            return mix(irradiance(uViewToWorld * N), g * uGridParams.y, cover);
        }
#endif
        return irradiance(uViewToWorld * N);
    }
    return mix(vec3(0.10, 0.09, 0.08), vec3(0.30, 0.33, 0.38), dot(N, uLightFrame[1]) * 0.5 + 0.5);
}
// Band i of the atlas (six bands, sharpest at the top) at Blender's equirectangular (u, v).
vec3 envBand(float u, float v, float i) {
    return texture2D(uEnvTex, vec2(u, (i + clamp(1.0 - v, 0.0078125, 0.9921875)) / 6.0)).rgb;
}
vec3 prefiltered(vec3 d, float r) {
    float u = dot(d.xy, d.xy) > 1e-12 ? 0.5 - atan(d.y, d.x) / (2.0 * PI) : 0.0;
    float v = atan(d.z, length(d.xy)) / PI + 0.5;
    // environment.ROUGHNESS_LEVELS: 0.15, 0.3, 0.45, 0.6, 0.8, 1.0
    float level = clamp(r <= 0.6 ? (r - 0.15) / 0.15 : 3.0 + (r - 0.6) / 0.2, 0.0, 5.0);
    float i0 = floor(level);
    return mix(envBand(u, v, i0), envBand(u, v, min(i0 + 1.0, 5.0)), level - i0);
}
// Environment specular for GGX alpha a; the rig's version is its sky/ground ambient term.
vec3 envSpecular(vec3 N, vec3 V, vec3 F0, vec3 F90, float a, vec3 ambient) {
    if (!uLightingEnabled) return vec3(0.0);
    if (uLighting == 1) {
        float r = sqrt(a), nv = max(dot(N, V), 1e-4);
        vec4 k = r * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
        float b = min(k.x * k.x, exp2(-9.28 * nv)) * k.x + k.y;
        vec2 ab = vec2(-1.04, 1.04) * b + k.zw;
        return prefiltered(uViewToWorld * reflect(-V, N), r) * (F0 * ab.x + F90 * ab.y);
    }
    return (F0 + (F90 - F0) * pow(1.0 - max(dot(N, V), 0.0), 5.0)) * ambient * (1.0 - 0.6 * a);
}
float srgbEncode(float x) { return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
// uTonemap 2, the game's final display chain for the Level atmosphere lighting (decoded from the Veldin capture; the
// exposure is that frame's runtime value, assumed for other levels; nwo/levels/display.py is the CPU reference):
// exposure, the 1D tone curve over log2 [-8, 5] (table row 32, 1024 samples), sRGB, then the atmosphere's 32^3
// colour-grade LUT sampled trilinearly (blue slabs side by side in rows 0-31; bilinear in red and green inside a slab).
const float GAME_EXPOSURE = 4.553783893585205;
float gameCurve(float c) {
    float u = clamp((log2(max(c, 1e-10)) + 8.0) / 13.0, 0.0, 1.0);
    return texture2D(uGradeTex, vec2((u * 1023.0 + 0.5) / 1024.0, 32.5 / 33.0)).r;
}
vec3 gameGrade(vec3 c) {
    vec3 p = clamp(c, 0.0, 1.0) * 31.0;
    float slab = min(floor(p.b), 30.0), f = p.b - slab;
    float y = (p.g + 0.5) / 33.0;
    vec3 a = texture2D(uGradeTex, vec2((slab * 32.0 + p.r + 0.5) / 1024.0, y)).rgb;
    vec3 b = texture2D(uGradeTex, vec2((slab * 32.0 + 32.0 + p.r + 0.5) / 1024.0, y)).rgb;
    return mix(a, b, f);
}
vec3 gameDisplay(vec3 color) {
    color *= GAME_EXPOSURE;
    vec3 t = vec3(gameCurve(color.r), gameCurve(color.g), gameCurve(color.b));
    return gameGrade(vec3(srgbEncode(t.r), srgbEncode(t.g), srgbEncode(t.b)));
}
// uTonemap 3, Rift Apart's display (nwo/games/rcra/display.py, decoded from RiftApart.exe): its ACES 1.0 lookup in the
// grade table's layout, sampled at the game's log2 coordinate. No atmosphere colour-correction LUT, bloom or auto-exposure.
vec3 riftApartDisplay(vec3 color) { return gameGrade(log2(max(color, vec3(1e-30))) * 0.0625 + 0.65625); }
vec3 display(vec3 color) {
    if (uTonemap == 4) return color;   // float scene target: blended in linear, tonemapped once by HDR_RESOLVE_FRAGMENT
    color *= uExposure;
    if (uTonemap == 2) return gameDisplay(color);
    if (uTonemap == 3) return riftApartDisplay(color);
    if (uTonemap == 1) {   // Khronos PBR Neutral: start compression 0.76, desaturation 0.15
        float x = min(color.r, min(color.g, color.b));
        color -= x < 0.08 ? x - 6.25 * x * x : 0.04;
        float peak = max(color.r, max(color.g, color.b));
        if (peak >= 0.76) {
            float newPeak = 1.0 - 0.0576 / (peak - 0.52);
            color *= newPeak / peak;
            color = mix(color, vec3(newPeak), 1.0 - 1.0 / (0.15 * (peak - newPeak) + 1.0));
        }
        color = clamp(color, 0.0, 1.0);
        return vec3(srgbEncode(color.r), srgbEncode(color.g), srgbEncode(color.b));
    }
    color = color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14);   // ACES fit
    return pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
}
"""
# RC_SCENE_SHADOW (the level viewer's forward glass program) takes the scene helpers without the lightgrid ambient path,
# so only the forward kinds that call them (the window glass sun visibility) change.
LIGHTING += "\n#if defined(RC_SCENE_EFFECTS) || defined(RC_SCENE_SHADOW)\n" + SCENE_HELPERS + "\n#else\nfloat sceneAO(){return 1.0;}\nfloat sceneShadow(vec3 p,vec3 N){return 1.0;}\nfloat sceneSpecularOcclusion(vec3 N,vec3 V,float a){return 1.0;}\n#endif\n"
LIGHTING_UNIFORMS = (*SCENE_UNIFORMS, "uLighting", "uLightingEnabled", "uLightFrame", "uViewToWorld", "uSH", "uEnvTex", "uSunDir", "uSunColour", "uTonemap", "uExposure", "uGradeTex", "uFogOn", "uFogColour", "uFogA", "uFogB", "uFogAlpha", "uFogBeta", "uFogMisc")

# Attribute locations for the two 4-wide skin influence sets. NVIDIA aliases the
# built-ins to fixed slots (0 vertex, 2 normal, 3 colour, 4 secondary colour,
# 5 fog, 8+ texcoords), and a collision fails the link, so use 1, 6, 7 and 9
# (texcoord 1, which the shader never reads).
ATTRIBUTES = {"aJoints0": 1, "aJoints1": 6, "aWeights0": 7, "aWeights1": 9}
STATIC_VECTOR_ATTRIBUTE = 4
TANGENT_ATTRIBUTE = 5   # decoded vertex tangent (unaliased fog-coordinate slot, as 4 is for the static vector)
UV1_ATTRIBUTE = 3   # second UV pair (native_model.secondary_uv) in the colour slot, which no vertex shader reads
BONE_TEXTURE_UNIT = 3
ROCK_TEXTURE_UNIT = 15   # RockBlend sole new sampler, four tiled source slices
ROCK_ALPHA_ATTRIBUTE = 14
GROUND_BLEND_ATTRIBUTE = 15
# Rift Apart vertex colour (rcra_glsl.vertex_source, model viewer only): the level viewer's aInst0 slot, aliasing texcoord 2,
# which no model-viewer program reads.
RCRA_COLOUR_ATTRIBUTE = 10
# Rift Apart effect-quad corner and facing (rcra_glsl.BILLBOARD_VERTEX, model viewer only): the level viewer's aInst1 slot,
# aliasing texcoord 3, which no model-viewer program reads.
RCRA_BILLBOARD_ATTRIBUTE = 11
GLOW_PARALLAX_TEXTURE_UNIT = 13   # prompt 08; existing unit 5 carries the light mask
VEHICLE_PALETTE_TEXTURE_UNIT = 10   # EB1AC2CD second palette; prompt 05 reservation
PICK_TEXTURE_UNIT = 4   # colour-pick palette (blarg_saucer_colorpick)
ARCH_SEQUENCE_TEXTURE_UNIT = 8   # frozen AAED778C sequence; prompt 03 reservation
BNG_DETAIL_TEXTURE_UNIT = 11   # prompt 06 normal detail only
TINT_DETAIL_TEXTURE_UNIT = 9   # ColorTintVariants; sole new sampler for prompt04
PARALLAX_HEIGHT_TEXTURE_UNIT = 12   # separate source height-alpha slot
TINT_MASK_TEXTURE_UNIT = 5   # _h tint mask (mo_gbl_color_tint_01)
LEAF_CMA_TEXTURE_UNIT = 7   # Novalis tree leaf cma (rp_nov_plant_tree_foliage_transparent); the only free unit
RETICLE_TEXTURE_UNIT = 0  # Victor reticle reuses the unbound _c sampler; its bounded rule has no _c read
# Bones live in a 1-row RGBA32F texture (4 texels = one row-major matrix):
# a uniform array runs out of vertex constants near 200 joints (Clank has 150,
# bucketed to 256 it failed with NVIDIA C6020).
MAX_JOINTS = 4096

VERTEX = """
#version 120
uniform bool uSkin;
uniform sampler2D uBoneTex;
uniform float uBoneWidth;     // texels = 4 * joints
attribute vec4 aJoints0; attribute vec4 aJoints1;
attribute vec4 aWeights0; attribute vec4 aWeights1;
varying vec3 vPos; varying vec3 vNrm; varying vec2 vUV;
varying vec3 vTintWorldPos; varying vec3 vTintWorldNrm; varying vec3 vTintViewOffset; varying vec3 vTintWorldTan;
varying mat3 vNativeToView;   // native Y-up vectors to view space (the model payload is in the display basis (x, -z, y))
attribute float aRockAlpha; varying float vRockAlpha;
attribute vec3 aGroundBlend; varying vec3 vGroundBlend;
attribute vec3 aStaticPackedVector; varying vec3 vStaticPackedVector;
// Decoded vertex tangent, w the stored bitangent sign (position w); zero when the mesh has no decoded tangent.
attribute vec4 aTangent; varying vec3 vTangent; varying float vTangentSign;
attribute vec2 aUV1; varying vec2 vUV1;   // second UV pair (read by the window glass rule only)
// Rows of joint j's row-major skin matrix, as the columns of its transpose.
mat4 boneT(float j) {
    float x = j * 4.0 + 0.5;
    return mat4(texture2DLod(uBoneTex, vec2(x / uBoneWidth, 0.5), 0.0),
                texture2DLod(uBoneTex, vec2((x + 1.0) / uBoneWidth, 0.5), 0.0),
                texture2DLod(uBoneTex, vec2((x + 2.0) / uBoneWidth, 0.5), 0.0),
                texture2DLod(uBoneTex, vec2((x + 3.0) / uBoneWidth, 0.5), 0.0));
}
void main() {
    vec4 p = gl_Vertex; vec3 n = gl_Normal; vec3 tn = aTangent.xyz; vTangentSign = aTangent.w;
    vRockAlpha = aRockAlpha * aRockAlpha;
    vGroundBlend = vec3(aGroundBlend.xy * aGroundBlend.xy * aGroundBlend.z, aGroundBlend.z);
    // This opt-in source input is supplied separately from the unit shading normal.
    // The model viewer payload is in display basis (x, -z, y); return it to native Y-up.
    vStaticPackedVector = vec3(aStaticPackedVector.x, aStaticPackedVector.z, -aStaticPackedVector.y);
    float total = dot(aWeights0, vec4(1.0)) + dot(aWeights1, vec4(1.0));
    if (uSkin && total > 1e-4) {
        mat4 t = boneT(aJoints0.x) * aWeights0.x + boneT(aJoints0.y) * aWeights0.y
               + boneT(aJoints0.z) * aWeights0.z + boneT(aJoints0.w) * aWeights0.w
               + boneT(aJoints1.x) * aWeights1.x + boneT(aJoints1.y) * aWeights1.y
               + boneT(aJoints1.z) * aWeights1.z + boneT(aJoints1.w) * aWeights1.w;
        // v * transpose(M) == M * v
        p = gl_Vertex * t; n = (vec4(gl_Normal, 0.0) * t).xyz; tn = (vec4(aTangent.xyz, 0.0) * t).xyz;
    }
    vTangent = gl_NormalMatrix * tn;
    vTintWorldPos = vec3(p.x, p.z, -p.y); vTintWorldNrm = vec3(n.x, n.z, -n.y); vTintWorldTan = vec3(tn.x, tn.z, -tn.y);
    vec4 view = gl_ModelViewMatrix * p;
    // Camera-to-vertex offset in the vTintWorldPos frame (affine, so it interpolates exactly).
    vec3 o = (gl_ModelViewMatrixInverse * vec4(view.xyz, 0.0)).xyz; vTintViewOffset = vec3(o.x, o.z, -o.y);
    vPos = view.xyz; vNrm = gl_NormalMatrix * n; vUV = gl_MultiTexCoord0.xy; vUV1 = aUV1;
    vNativeToView = gl_NormalMatrix * mat3(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0);
    gl_Position = gl_ProjectionMatrix * view;
}
"""

FRAGMENT = """
#version 120
#extension GL_ARB_shader_texture_lod : enable
uniform bool uRockBlend; uniform sampler3D uRockTex; uniform vec3 uRockSrgb;
uniform vec4 uRockScale0; uniform vec4 uRockScale1;
uniform vec3 uRockTint; uniform vec4 uRockP; // exponent, tint amount, mask strength, sharpness
uniform vec3 uRockBreakup; // A3DAA047: enabled, 1/max(1e-5, world tile T), layer UV scale U
uniform bool uCraterBlend; uniform vec4 uCraterP; // E22E4D93: 1/world tile CB2[3], g UV scale CB2[1], squared paint V for vertices without a key (0 in the game), crater UV scale CB2[4]
uniform bool uMudBlend; uniform vec4 uMudP0; uniform vec4 uMudP1; uniform vec4 uMudP2; // uMudP2: grain UV scale CB2[10], sand normal UV scale CB2[9], sand normal strength CB2[2]
// // 8A581B9D: (CB2[1], CB2[6], 1/world tile CB2[8], 1 - CB2[5]), (sand UV scale CB2[4], mud UV scale CB2[7], gloss scale CB2[0], mud F0 factor)
uniform vec4 uPuddleSludge; // CC985D80: (CB2[2] UV scale, CB2[13] dry gloss scale, CB2[14] dry F0 scale, enabled)
uniform bool uGrassBlend; uniform vec4 uGrassP; // A814EDCF: CB2[0], tile/g9 UV scale CB2[1], rock UV scale CB2[6], 1/world tile CB2[4]
// 35571F99 (Coral Underwater): ten layers on the unit-15 volume (slice order CORAL_BLEND_VOLUME_ROLES), each with its own texel scale and
// stored-value sRGB flag. uCoralA = height-blend width CB2[13], water top CB2[14], fade range CB2[15], 0.333 CB0[99] (static: 0);
// uCoralB = coral F0 and gloss scales CB2[1], CB2[2], base F0 and gloss scales CB2[11], CB2[12]; uCoralNoise = noise scales CB2[8], CB2[9],
// CB2[10]; uCoralScroll = per-noise (x, y, z) scroll; uCoralPaint = squared review fallback for vertices without paint.
uniform bool uCoralBlend; uniform vec4 uCoralA; uniform vec4 uCoralB; uniform vec3 uCoralNoise; uniform vec3 uCoralScroll[3];
uniform vec2 uCoralPaint; uniform vec2 uCoralScale[10]; uniform float uCoralSrgb[10];
// 0440BD68 (gas_rock_sediment_01, uSedKind 1) and 2CF602BD (gbl_rock_ds_sediment_01, uSedKind 2): five layers on the unit-15 volume
// (SEDIMENT_VOLUME_ROLES). gas: uSedA = gradient start CB2[1], end CB2[2], slag weight start CB2[4], end CB2[5]; uSedB = gloss scale CB2[0],
// F0 scale CB2[3]. gbl: uSedA = world tile CB2[0], noise scales CB2[1], CB2[2], height tile CB2[6]; uSedB = F0 scale CB2[3], cliff gloss
// scale CB2[4], wall gloss scale CB2[5]. uSedPaint = squared review fallback of the vertex red for vertices without paint (gbl).
uniform int uSedKind; uniform vec4 uSedA; uniform vec4 uSedB; uniform float uSedPaint; uniform vec2 uSedScale[5]; uniform float uSedSrgb[5];
varying mat3 vNativeToView;
#define SED(I, UV) texture3D(uRockTex, vec3(fract(UV) * uSedScale[I], (float(I) + 0.5) / 5.0))
#define SED_LIN(I, UV) (uSedSrgb[I] > 0.5 ? linear(SED(I, UV).rgb) : SED(I, UV).rgb)
#define CORAL(I, UV) texture3D(uRockTex, vec3(fract(UV) * uCoralScale[I], (float(I) + 0.5) / 10.0))
#define CORAL_LIN(I, UV) (uCoralSrgb[I] > 0.5 ? linear(CORAL(I, UV).rgb) : CORAL(I, UV).rgb)
varying float vRockAlpha; varying vec3 vGroundBlend;
uniform int uMode;           // 0 solid, 1 base colour, 2 game BRDF, 3 flat colour (wireframe)
uniform vec3 uColor;
uniform sampler2D uTexC; uniform sampler2D uTexG; uniform sampler2D uTexN;
uniform bool uHasC; uniform bool uHasG; uniform bool uHasN;
uniform bool uSrgbC; uniform bool uSrgbG;
uniform int uGMode;           // 0 coloured F0 + gloss alpha, 1 basic_skin (grey, cap 0.5), 2 grey (R gloss, G specular)
uniform float uSpecScale; uniform float uGlossScale;
uniform bool uTwoColorMetal;
uniform vec3 uMetalDiffuseA; uniform vec3 uMetalDiffuseB;
uniform vec3 uMetalSpecA; uniform vec3 uMetalSpecB;
uniform vec4 uMetalP; // tint power, rim-gloss power, C texture scale, normal strength
uniform bool uParallax; uniform bool uParallaxNormal; uniform bool uHasParallaxHeight;
uniform sampler2D uTexParallaxHeight; uniform vec4 uParallaxP; // H, face/grazing steps, fade
uniform bool uFoliage; // FE32FE79/1E0AE45A close-range normal z weight
uniform int uAlphaOut; // 1 (level decals): write _c.a as the fragment alpha; 2 (alpha panes): sat(sat(_c.a) uPaneOpacity); 0 = 1.0
uniform float uPaneOpacity; // alpha panes: attribute0.w, the material opacity byte 22 / 255 (textures 'alpha_pane')
uniform float uAlphaCut; // leaf cut-out: discard when _c.a < threshold (0 = off); threshold inferred, see textures.FOLIAGE_ALPHA_CUTOFF
// Novalis tree leaf colour, rp_nov pass-0 writer 0476D929. uLeafP = (E, S, mapped-normal Fresnel, unused);
// palette U is a frozen preview input (textures.LEAF_PALETTE_U_PLACEHOLDER).
uniform bool uLeafColour; uniform vec4 uLeafP; uniform vec3 uLeafPalette; // uLeafPalette = cmb ramp sample
uniform bool uLiquidFlow; uniform vec3 uLiquidUV; // EA6006F6/BACB8758 C/G coordinates, time=0
uniform bool uFlatSurface; uniform vec3 uFlatColour; uniform vec4 uFlatSpec; uniform vec3 uFlatF0; // uFlatSpec: grey F0, gloss, texture-sum albedo (writer 16541306), coloured F0 (uFlatF0)
// Constant surfaces: basic_emissive 452EDC8C, goo floor 4A73CC38, basic_flat_color D169A814
uniform bool uBasicFlatColor; uniform float uBasicFlatEmissionScale; // D169A814: independent CB2 colour * scale additive output
uniform bool uVictorReticle; uniform sampler2D uTexReticle; uniform bool uHasReticle; uniform vec4 uReticleP; uniform vec3 uReticleF0;
uniform bool uFresnelTint; uniform vec3 uFresnelC; uniform float uFresnelE; // Novalis glow mushroom F69ADC40 albedo tint
uniform bool uCrateTint; uniform vec3 uCrateC; // crate_chunks_damage writers 32615317 / CB9B3AC2: intact-crate albedo multiplier
// Hair_NewSpec_01 forward pass 94CE8CCE: uHairA = constant albedo, uHairB = F0 colour (x _g.G), uHairP = (rim exponent E,
// gloss scale, diffuse sigma (unused by the Lambert viewer diffuse), normal strength).
uniform bool uHair; uniform vec3 uHairA; uniform vec3 uHairB; uniform vec4 uHairP;
// basic_skin deferred writers 9AAD640B (uSkinKind 1) / 0E6CC87B (2): uSkinA = (cap, gloss Fresnel, spec Fresnel, exponent),
// uSkinB = (albedo, gloss, spec, gloss2), uSkinC = (spec2, detail UV scale, detail blend, unused).
uniform int uSkinKind; uniform vec4 uSkinA; uniform vec4 uSkinB; uniform vec4 uSkinC;
uniform sampler2D uTexCma; uniform bool uHasCma; uniform bool uSrgbCma;
uniform bool uLinearZ; // basic_colored_spec 63EEBF51: normal z = 1 - x*x - y*y
uniform bool uZaFresnel; uniform float uZaFresnelPower; // za_basic_normal_gloss geometry-normal rim suppression
uniform bool uSelfLitG;       // self-lit mask from _g.B instead of _c.a
uniform float uK;
uniform bool uPuddles; uniform sampler2D uPuddleTex; uniform bool uHasPuddleAtlas;
uniform vec4 uPuddle0; uniform vec4 uPuddle1; uniform vec4 uPuddle2; uniform vec3 uPuddle3;
uniform vec4 uPuddleNoiseScale; uniform vec4 uPuddleRippleScale;
uniform int uGlowKind; uniform vec3 uGlowColour; uniform vec4 uGlowP; // depth, bias, environment scale, vertex multiplier
uniform sampler2D uTexGlowParallax; uniform bool uHasGlowParallax; uniform bool uSrgbGlowParallax; uniform bool uSrgbGlowMask;
uniform int uBngKind; uniform vec3 uBngColour; uniform vec4 uBngP;
uniform vec3 uBngDetail; uniform sampler2D uTexBngDetail; uniform bool uHasBngDetail;
uniform sampler2D uTexP; uniform bool uHasP; uniform bool uSrgbP;
uniform vec3 uPick;           // colour pick: scale, blend, palette u (mask = _c.a)
uniform vec3 uSpecTint;       // F0 multiplier (mo_gbl_color_tint_01 0x6B591974; 1 elsewhere)
uniform bool uTint; uniform vec3 uTintA; uniform vec3 uTintB;
uniform vec4 uTintP;          // power A, power B, weight B, _h mask on weight B
uniform int uTintVariant; // 0 base, 1 random, 2 detail, 3 world, 4 world normal
uniform vec3 uTintPalette; uniform float uTintPaletteBlend;
uniform vec3 uTintDetailP; // scale, normal strength, unused
uniform vec3 uTintWorldOrigin;
uniform sampler2D uTexTintDetail; uniform bool uHasTintDetail; uniform bool uSrgbTintDetail;
uniform float uTintM;         // weight A per unit _h
uniform sampler2D uTexH; uniform bool uHasH;
uniform bool uArchSequence; uniform sampler2D uTexSequence; uniform bool uHasSequence;
uniform vec3 uArchColour; uniform vec4 uArchP; // intensity, linear multiplier, mask bias, power
uniform bool uVehicle; uniform sampler2D uTexVehicleP2; uniform bool uHasVehicleP2; uniform bool uSrgbVehicleP2;
uniform vec3 uVehicleA; uniform vec3 uVehicleB; uniform vec3 uVehicleP; // palette blend, rim suppression
uniform float uArchPhase; // t=0; instance interpolants frozen to zero
uniform bool uFacingGlow; uniform vec4 uFacingGlowP; uniform vec3 uFacingGlowQ; // amplitude, exponent, a scale, a offset; bias, g scale
uniform bool uZurkon; uniform vec4 uZurkonP; uniform vec4 uZurkonQ; uniform vec3 uZurkonGlow; uniform vec3 uZurkonTint; uniform bool uSrgbZurkonTint;
// 2F0F9452: P = F0 scale, gloss scale, rim weight, rim exponent; Q = facing exponent, glow gain, texture tint (1/0), unused
uniform bool uBrightCentre; uniform bool uBrightWhite; uniform vec3 uBrightEdge; uniform vec3 uBrightColour; uniform vec4 uBrightP; // D14A48D7: exponent, weight, F0, gloss^2
varying vec3 vPos; varying vec3 vNrm; varying vec2 vUV;
varying vec3 vTintWorldPos; varying vec3 vTintWorldNrm; varying vec3 vTangent; varying vec3 vTintViewOffset;
varying vec3 vTintWorldTan; varying float vTangentSign;
const float PI = 3.14159265;
vec3 linear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
// 0440BD68 t853..t976: cube-face projection of the native position by the dominant axis of the front-face corrected normal (ties go to X,
// then Y), rotated 1 radian and scaled 0.125. Returns the slag texture coordinate; `cols` takes the slag tangent normal (sx, sy, sz) to a
// native vector (the columns were read off the writer's output for each face).
vec2 sedimentFace(out mat3 cols) {
    vec3 wn = normalize(vTintWorldNrm), an = abs(wn); if (!gl_FrontFacing) wn = -wn;
    vec3 wp = vTintWorldPos; float c = 0.5403023, s = 0.8414710; vec2 pq;
    if (an.x >= an.y && an.x >= an.z) {
        float sg = wn.x > 0.0 ? 1.0 : -1.0; pq = vec2(-sg * wp.z, -wp.y);
        cols = sg > 0.0 ? mat3(0.0, s, -c, 0.0, c, s, 1.0, 0.0, 0.0) : mat3(0.0, s, c, 0.0, c, -s, -1.0, 0.0, 0.0);
    } else if (an.y >= an.x && an.y >= an.z) {
        float sg = wn.y > 0.0 ? 1.0 : -1.0; pq = vec2(wp.x, sg * wp.z);
        cols = sg > 0.0 ? mat3(c, 0.0, -s, -s, 0.0, -c, 0.0, 1.0, 0.0) : mat3(c, 0.0, s, -s, 0.0, c, 0.0, -1.0, 0.0);
    } else {
        float sg = wn.z > 0.0 ? 1.0 : -1.0; pq = vec2(sg * wp.x, -wp.y);
        cols = sg > 0.0 ? mat3(c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0) : mat3(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, -1.0);
    }
    return 0.125 * vec2(c * pq.x - s * pq.y, s * pq.x + c * pq.y);
}
// Native y of the normalised vertex tangent (attribute3); where no tangent stream is drawn the UV-derivative tangent stands in.
float sedimentTangentY() {
    vec3 t = vTintWorldTan;
    if (dot(t, t) == 0.0) {
        vec3 dp1 = dFdx(vTintWorldPos), dp2 = dFdy(vTintWorldPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        t = cross(dp2, vTintWorldNrm) * du1.x + cross(vTintWorldNrm, dp1) * du2.x;
    }
    return dot(t, t) > 0.0 ? normalize(t).y : 0.0;
}
vec3 overlayBlend(vec3 a, vec3 b) { return mix(2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b), step(vec3(0.5), a)); }
// @lighting
#ifdef GL_ARB_shader_texture_lod
// 5FADAD33 rel764-920: positive counts, original IMAGE_SAMPLE_D UV gradients.
vec2 parallaxUV(vec2 uv,vec2 D,int count,vec2 dx,vec2 dy) {
    float inv=1.0/float(count),depth=1.0,oldHeight=1.0;
    float upper=0.0,lower=0.0,hu=0.0,hl=0.0;vec2 p=uv;
    for(int i=0;i<count;i++) {
        p-=D*inv;float h=texture2DGradARB(uTexParallaxHeight,p,dx,dy).a;
        float nextDepth=depth-inv;
        if(h>nextDepth){upper=depth;lower=nextDepth;hu=oldHeight;hl=h;break;}
        oldHeight=h;depth=nextDepth;
    }
    float du=upper-hu,dl=lower-hl,intersection=0.0;
    if(du!=dl)intersection=(du*lower-upper*dl)/(du-dl);
    return uv-(1.0-intersection)*D;
}
// rel972/1048-1312/1448-1588: no saturate; source may brighten albedo.
float parallaxShadow(vec2 uv,vec2 ls,vec2 dx,vec2 dy) {
    float base=texture2DGradARB(uTexParallaxHeight,uv,dx,dy).a;
    float a=2.0*(texture2DGradARB(uTexParallaxHeight,uv+0.7699999809265137*ls,dx,dy).a-base)+(-1.5399999618530273);
    a=max(a,4.0*(texture2DGradARB(uTexParallaxHeight,uv+0.6600000262260437*ls,dx,dy).a-base)+(-2.640000104904175));
    a=max(a,1.0*(texture2DGradARB(uTexParallaxHeight,uv+0.8799999952316284*ls,dx,dy).a-base)+(-0.8799999952316284));
    a=max(a,6.0*(texture2DGradARB(uTexParallaxHeight,uv+0.550000011920929*ls,dx,dy).a-base)+(-3.3000001907348633));
    a=max(a,8.0*(texture2DGradARB(uTexParallaxHeight,uv+0.4399999976158142*ls,dx,dy).a-base)+(-3.5199999809265137));
    a=max(a,10.0*(texture2DGradARB(uTexParallaxHeight,uv+0.33000001311302185*ls,dx,dy).a-base)+(-3.3000001907348633));
    a=max(a,12.0*(texture2DGradARB(uTexParallaxHeight,uv+0.2199999988079071*ls,dx,dy).a-base)+(-2.6399998664855957));
    return 1.0-0.6000000238418579*a;
}
#else
// No implicit-gradient fallback: viewport disables POM and exposes a capability warning.
vec2 parallaxUV(vec2 uv,vec2 D,int count,vec2 dx,vec2 dy){return uv;}
float parallaxShadow(vec2 uv,vec2 ls,vec2 dx,vec2 dy){return 1.0;}
#endif
vec3 ggx(vec3 N, vec3 V, vec3 L, vec3 F0, vec3 F90, float a) {
    vec3 H = normalize(L + V);
    float NdL = max(dot(N, L), 0.0), NdV = max(dot(N, V), 1e-4), NdH = max(dot(N, H), 0.0);
    float a2 = a * a, d = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * d * d), k = a * 0.5;
    float G = NdL / (NdL * (1.0 - k) + k) * NdV / (NdV * (1.0 - k) + k);
    vec3 F = F0 + (F90 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    return D * G * F / max(4.0 * NdL * NdV, 1e-4) * NdL;
}
// Model-viewer effect light (nwo/viewer/idle_effect.py, the health crate's idle-effect light): view-space position,
// w = 1 / radius, and colour; zero colour (the default) is off. Radius, falloff (1 - d/R)^4 and the unit scale are
// inferred stand-ins; only the hue and the captured colour are game values. w <= 0 (every other model) is off: the
// callers then skip both terms, since L = V there and ggx() can reach D = 0/0 (NaN x 0 is still NaN, drawn black).
uniform vec4 uPreviewLightPos; uniform vec3 uPreviewLightColour;
float previewLightWeight(out vec3 L) {
    vec3 delta = uPreviewLightPos.xyz - vPos; float d = length(delta);
    L = delta / max(d, 0.0001);
    if (uPreviewLightPos.w <= 0.0) return 0.0;
    return pow(clamp(1.0 - d * uPreviewLightPos.w, 0.0, 1.0), 4.0);
}
// Shared surface lighting: hand rules and native DAGs use identical closures.
vec3 deferredDiffuse(vec3 N, vec3 albedo) {
    if (!uLightingEnabled) return albedo;
#ifndef RC_SCENE_EFFECTS
    vec3 previewL; float previewW = previewLightWeight(previewL);
    vec3 preview = previewW > 0.0 ? uPreviewLightColour * previewW * max(dot(N, previewL), 0.0) : vec3(0.0);
    return albedo * ((max(dot(N, rigKey()), 0.0) * keyColour()
        + max(dot(N, rigFill()), 0.0) * fillColour() + ambientLight(N)) / PI * diffuseScale() + preview);
#else
    sceneCaptureNormal=N;float A=sceneAO();float NdK=max(dot(N,rigKey()),0.0),Sh=sceneShadow(vPos,N);
    vec3 D=(NdK*keyColour()*Sh
        +max(dot(N,rigFill()),0.0)*fillColour()*(0.5+0.5*A)+ambientLight(N)*A*sceneShadowedAmbient(Sh,NdK))/PI*diffuseScale();
#ifdef RC_SCENE_EFFECTS
    if(uSceneEnabled)for(int i=0;i<32;i++)if(i<uSceneLightCount){
        vec3 delta=uSceneLightPos[i].xyz-vPos;float d=length(delta);
        vec3 L=delta/max(d,0.0001);float w=pow(clamp(1.0-d*uSceneLightPos[i].w,0.0,1.0),4.0);
        float nl=max(dot(N,L),0.0);D+=uSceneLightColour[i]*w*sceneSpot(i,L)*nl*nl*(0.5+0.5*A);
    }
#endif
    return albedo*D;
#endif
}
vec3 deferredSpecular(vec3 N, vec3 V, vec3 F0, float gloss) {
    if (!uLightingEnabled) return vec3(0.0);
    vec3 F90 = clamp(60.0 * F0, 0.0, 1.0);
    float a = pow(2.0, -5.5 * gloss);
#ifndef RC_SCENE_EFFECTS
    vec3 previewL; float previewW = previewLightWeight(previewL);
    vec3 S = ggx(N,V,rigKey(),F0,F90,a)*keyColour()
        + ggx(N,V,rigFill(),F0,F90,a)*fillColour()
        + envSpecular(N,V,F0,F90,a,ambientLight(N));
    if (previewW > 0.0) S += ggx(N,V,previewL,F0,F90,a)*uPreviewLightColour*previewW;
    return S;
#else
    vec3 S=ggx(N,V,rigKey(),F0,F90,a)*keyColour()*sceneShadow(vPos,N)
        + ggx(N,V,rigFill(),F0,F90,a)*fillColour()
        + envSpecular(N,V,F0,F90,a,ambientLight(N))*sceneSpecularOcclusion(N,V,a);
#ifdef RC_SCENE_EFFECTS
    if(uSceneEnabled)for(int i=0;i<32;i++)if(i<uSceneLightCount){
        vec3 delta=uSceneLightPos[i].xyz-vPos;float d=length(delta);
        float w=pow(clamp(1.0-d*uSceneLightPos[i].w,0.0,1.0),4.0);
        S+=ggx(N,V,delta/max(d,0.0001),F0,F90,a)*uSceneLightColour[i]*w*sceneSpot(i,delta/max(d,0.0001));
    }
#endif
    return S;
#endif
}
// Forward light-list lobe of 33C21955 (basic_normal_gloss_aniso_incan, bng kind 5): anisotropic GGX
// D = 1 / (pi aT aB ((T.H / aT)^2 + (B.H / aB)^2 + (N.H)^2)^2) with T the interpolated vertex tangent and B across it,
// Smith-Schlick k = (0.353553 (av + 1))^2 with av = 0.75 min(aT, aB) + 0.25 max(aT, aB), F = F0 + (sat(60 F0) - F0)(1 - V.H)^5.
float anisoVisAlpha(float aT, float aB) { return 0.75 * min(aT, aB) + 0.25 * max(aT, aB); }
vec3 ggxAniso(vec3 N, vec3 V, vec3 L, vec3 T, vec3 B, vec3 F0, vec3 F90, float aT, float aB) {
    vec3 H = normalize(L + V);
    float NdL = max(dot(N, L), 0.0), NdV = max(dot(N, V), 1e-4), NdH = max(dot(N, H), 0.0);
    float th = dot(T, H) / aT, bh = dot(B, H) / aB, d = th * th + bh * bh + NdH * NdH;
    float q = 0.3535533 * (anisoVisAlpha(aT, aB) + 1.0), k = q * q;
    float DV = 1.0 / (PI * aT * aB * d * d * (NdV * (1.0 - k) + k) * (NdL * (1.0 - k) + k));
    vec3 F = F0 + (F90 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    return F * (0.25 * DV * NdL);
}
// The viewer rig replaces the light list as in deferredSpecular. PREVIEW: the environment term's roughness is not
// decoded; it takes the visibility alpha av.
vec3 anisoSpecular(vec3 N, vec3 V, vec3 T, vec3 B, vec3 F0, float aT, float aB) {
    if (!uLightingEnabled) return vec3(0.0);
    vec3 F90 = clamp(60.0 * F0, 0.0, 1.0);
    float av = anisoVisAlpha(aT, aB);
#ifndef RC_SCENE_EFFECTS
    return ggxAniso(N,V,rigKey(),T,B,F0,F90,aT,aB)*keyColour()
        + ggxAniso(N,V,rigFill(),T,B,F0,F90,aT,aB)*fillColour()
        + envSpecular(N,V,F0,F90,av,ambientLight(N));
#else
    vec3 S=ggxAniso(N,V,rigKey(),T,B,F0,F90,aT,aB)*keyColour()*sceneShadow(vPos,N)
        + ggxAniso(N,V,rigFill(),T,B,F0,F90,aT,aB)*fillColour()
        + envSpecular(N,V,F0,F90,av,ambientLight(N))*sceneSpecularOcclusion(N,V,av);
    if(uSceneEnabled)for(int i=0;i<32;i++)if(i<uSceneLightCount){
        vec3 delta=uSceneLightPos[i].xyz-vPos;float d=length(delta);
        float w=pow(clamp(1.0-d*uSceneLightPos[i].w,0.0,1.0),4.0);
        S+=ggxAniso(N,V,delta/max(d,0.0001),T,B,F0,F90,aT,aB)*uSceneLightColour[i]*w*sceneSpot(i,delta/max(d,0.0001));
    }
    return S;
#endif
}
// 8A581B9D blend weight: m = 1 - sat((1 - a)(6 - 5 H)), w = a + CB2[1] (m^CB2[6] - a) with a the squared vertex alpha and H the mask at UV0.
float mudWeight() {
    float mh = texture3D(uRockTex, vec3(fract(vUV) * uRockScale0.xy, 0.1)).r;
    if (uRockSrgb.x > 0.5) mh = linear(vec3(mh)).r;
    float mm = 1.0 - clamp((1.0 - vRockAlpha) * (6.0 - 5.0 * mh), 0.0, 1.0);
    float mt = mm > 0.0 ? pow(mm, uMudP0.y) : 0.0;
    return vRockAlpha + uMudP0.x * (mt - vRockAlpha);
}
// DB75867B material and terminal terms; frozen runtime leaves are stored in metadata.
vec3 puddleShade(vec3 G, vec3 V, vec3 c, vec2 g) {
    vec3 wp = -vTintWorldPos; // CB0[28..30] origin frozen to zero; native Y-up
    vec2 q = wp.xz - vec2(0.5);
    float sn=sin(uPuddle3.z), cn=cos(uPuddle3.z);
    bool sludge = uPuddleSludge.w > 0.5;
    vec2 noiseUV = uPuddle2.z*(vec2(0.5)+vec2(cn*q.x-sn*q.y,sn*q.x+cn*q.y));
    if (sludge) noiseUV = uPuddle2.z*wp.xz; // CC985D80 rel1276: CB2[15] x (camera - position).xz, no rotation
    float n=texture2D(uPuddleTex,fract(noiseUV)*uPuddleNoiseScale.xy+uPuddleNoiseScale.zw).r;
    float m=clamp((n-uPuddle0.x)/(uPuddle1.z-uPuddle0.x),0.0,1.0);
    float r=clamp((n-uPuddle0.z)/(uPuddle0.w-uPuddle0.z),0.0,1.0);
    float b=r+uPuddle2.y*(1.0-2.0*r);
    float rwS=clamp((m-.5*uPuddle1.z)/(1.0-uPuddle1.z),0.0,1.0);
    float hin=b+uPuddle2.x*g.x*(1.0-b);
    if (sludge) hin=mix(uPuddleSludge.y*hin,hin,rwS); // CC985D80: the dry (ripple weight 0) gloss input is scaled by CB2[13]
    float h=sqrt(clamp(hin,0.0,1.0));
    float gloss=-0.09090909361839294*log2(1.0-(1.0-exp2(-11.0*h))); // geometric AA=1
    vec3 F0=vec3(g.y*clamp(0.30000001192092896+uPuddle1.x*m,0.0,1.0));
    if (sludge) F0=mix(uPuddleSludge.z*F0,F0,rwS); // CC985D80: the dry F0 is scaled by CB2[14]
    vec3 D=c*(1.0-n*uPuddle2.w*m);
    vec3 N=G; float face=gl_FrontFacing?1.0:-1.0;
    if (uHasN) {
        // Derivative TBN substitutes for the native tangent interpolant; same source vector equation.
        vec3 dp1=dFdx(vPos),dp2=dFdy(vPos);vec2 du1=dFdx(vUV),du2=dFdy(vUV);
        vec3 p2=cross(dp2,G),p1=cross(G,dp1);
        vec3 T=p2*du1.x+p1*du2.x, B=p2*du1.y+p1*du2.y;
        T=normalize(T);B=normalize(-B);
        vec2 xy=texture2D(uTexN,sludge?vUV*uPuddleSludge.x:vUV).rg*2.0-1.0;
        vec3 baseN=face*normalize(T*xy.x+B*xy.y+G*(1.0-dot(xy,xy)));
        vec3 wn=normalize(vTintWorldNrm);vec3 an=abs(wn);vec2 p;
        bool yd=an.y>=an.x && an.y>=an.z, xd=an.x>=an.y && an.x>=an.z;
        // Match native independent initial selectors, including exact X/Y magnitude ties.
        p=vec2(xd?wp.z:wp.x,yd?-wp.z:-wp.y);
        if(xd)p.x*=-sign(face*wn.x);
        else if(yd)p.y=sign(face*wn.y)*wp.z;
        else p.x*=sign(face*wn.z);
        p-=vec2(.5);float a=uPuddle1.w*PI/180.0;
        // rel744: v10=B, v11=A; rel1512 samples (v5,v6), with V scroll (t=0).
        vec2 rippleUV=uPuddle0.y*(vec2(.5)+vec2(cos(a)*p.x-sin(a)*p.y,cos(a)*p.y+sin(a)*p.x));
        xy=(texture2D(uPuddleTex,fract(rippleUV)*uPuddleRippleScale.xy+uPuddleRippleScale.zw).rg*2.0-1.0)*clamp(uPuddle3.y,0.0,1.0);
        vec3 rippleN=face*normalize(T*xy.x+B*xy.y+G*(1.0-dot(xy,xy)));
        float rw=clamp((m-.5*uPuddle1.z)/(1.0-uPuddle1.z),0.0,1.0);
        N=mix(baseN,rippleN,rw); // source rel1892..1900 has NO final normalization
    } else N*=face;
    vec3 L1=rigKey(),L2=rigFill();
    vec3 C1=keyColour(),C2=fillColour();
    vec3 E=ambientLight(N);
#ifdef RC_SCENE_EFFECTS
    vec3 Dl=deferredDiffuse(N,vec3(1.0));
    vec3 S=deferredSpecular(N,V,F0,gloss);
#else
    vec3 Dl=(max(dot(N,L1),0.0)*C1+max(dot(N,L2),0.0)*C2+E)/PI*diffuseScale();
    vec3 F90=clamp(60.0*F0,0.0,1.0);float aa=exp2(-5.5*gloss);
    vec3 S=ggx(N,V,L1,F0,F90,aa)*C1+ggx(N,V,L2,F0,F90,aa)*C2;
    S+=envSpecular(N,V,F0,F90,aa,E);
#endif
    // probe opacity=0, instance fade=0. The sludge's parameter 12 is 75.0, a different quantity from the DB75867B probe mix, so it has no probe term.
    S=clamp(sludge?S:mix(S,F0*E,uPuddle3.x),0.0,1.0);
    sceneCaptureNormal=N;return uLightingEnabled ? S+D*Dl : D; // unlit inspection; same source surface
}
void main() {
    if (uMode == 3) { gl_FragColor = vec4(uColor, 1.0); return; }
    vec3 N = normalize(vNrm);
    // The basic_foliage writers (FE32FE79, B01E7CB2) never read the face: a back face writes the same vertex normal as the
    // front (grass cards carry straight-up normals, so both sides light like the ground beneath).
    if (!gl_FrontFacing && !uFoliage) N = -N;
    vec3 V = normalize(-vPos);
    float zaWeight = 1.0;
    if (uZaFresnel) { // E08357DC: CB2 dw2; use geometry normal before the tangent map
        zaWeight = 1.0 - clamp(pow(1.00100004673 - clamp(dot(N, V), 0.0, 1.0), uZaFresnelPower), 0.0, 1.0);
    }
    vec2 materialUV=vUV;float parallaxShadowWeight=1.0;
    if (uMode == 2 && uLiquidFlow) materialUV += uLiquidUV.xy;
    bool rockBreakup = uMode == 2 && uRockBlend && uRockBreakup.x > 0.5;
    if (rockBreakup) materialUV = vUV * uRockBreakup.z; // A3DAA047 rel448/472: U scales the layer g/n samples only
    if (uMode == 2 && uMudBlend) materialUV = vUV * uMudP1.y; // 8A581B9D: the mud normal is read at UV0 x CB2[7]
    if (uMode == 2 && uPuddles && uPuddleSludge.w > 0.5) materialUV = vUV * uPuddleSludge.x; // CC985D80: colour and normal at UV0 x CB2[2]
    vec3 pomT=vec3(0.0),pomB=vec3(0.0),pomN=normalize(vNrm);
    vec2 pomDx=dFdx(vUV),pomDy=dFdy(vUV);
    if(uMode==2 && uParallaxNormal) {
        vec3 dp1=dFdx(vPos),dp2=dFdy(vPos);
        vec3 t=cross(dp2,pomN)*pomDx.x+cross(pomN,dp1)*pomDy.x;
        vec3 b=cross(dp2,pomN)*pomDx.y+cross(pomN,dp1)*pomDy.y;
        float ndv=dot(pomN,V);
        int count=int(mix(uParallaxP.z,uParallaxP.y,clamp(ndv,0.0,1.0)));
        // Preview guard for singular rays/degenerate UV frames; absent from source.
        if(dot(t,t)>0.0 && dot(b,b)>0.0) {
            pomT=normalize(t);pomB=-normalize(b);
        }
        if(uParallax && uHasParallaxHeight && count>0 && ndv!=0.0 && dot(pomT,pomT)>0.0) {
            float face=gl_FrontFacing?1.0:-1.0;
            vec2 D=face*uParallaxP.x*uParallaxP.w*vec2(dot(pomT,V),-dot(pomB,V))/ndv;
            // Finite-ray preview guard; source does not define a controlled overflow policy.
            if(abs(D.x)<=3.4e38 && abs(D.y)<=3.4e38) {
            materialUV=parallaxUV(vUV,D,count,pomDx,pomDy);
            vec3 light=rigKey(); // viewer key replaces CB0[128..130]
            vec2 ls=1.25*uParallaxP.x*uParallaxP.w*vec2(dot(pomT,light),-dot(pomB,light));
            parallaxShadowWeight=parallaxShadow(materialUV,ls,pomDx,pomDy);
            }
        }
    }
    vec4 c = uHasC ? texture2D(uTexC, materialUV) : vec4(uColor, 0.0);
    if (uHasC && c.a < uAlphaCut) discard;
    vec3 albedo = (uMode >= 1 && uHasC) ? (uSrgbC ? linear(c.rgb) : c.rgb) : linear(uColor);
    if (uMode == 2 && uVictorReticle) {
        // EB9C8254 lowered deferred outputs: UNORM albedo, constant F0/gloss, and separate self-lit scalar.
        float d = length(vUV - vec2(0.5)), b = 1.0 - d, e = abs(b), ring = uReticleP.z;
        vec3 sourceAlbedo = 2.0 * uReticleP.w * vec3(e, e + ring * (pow(e, 10.0) - e),
            b*b + ring * (pow(e, 20.0) - b*b));
        albedo = clamp(sourceAlbedo, 0.0, 1.0); // MRT1 is normalized albedo.
    }

    if (uMode >= 1 && uFacingGlow) albedo = vec3(1.0); // 0CD2AAFB: no albedo input, v76-v78 = 1
    if (uMode == 2 && uBrightCentre && uBrightWhite) albedo = vec3(1.0); // preview override: white_c stands in for the unbound _c
    if (uMode == 2 && uFlatSurface) albedo = uBasicFlatColor ? vec3(0.0) : (uFlatSpec.z > 0.5 && uHasC) ? uFlatColour * (c.r + c.g + c.b) : uFlatColour; // D169A814 has no diffuse albedo term; 16541306 scales it by the _c channel sum
    if (uMode == 2 && uPuddles && uHasPuddleAtlas) {
        vec3 g=texture2D(uTexG,vUV).rgb;if(uSrgbG)g=linear(g);
        vec3 color=puddleShade(normalize(vNrm),V,albedo,g.rg);
        gl_FragColor=vec4(displayFog(color),1.0);return;
    }
    if (uMode == 2 && uHasC && uHasP && !uVehicle && !uTint) {
        // blarg_saucer_colorpick writer: albedo + blend*a*albedo*(scale*a*pick - 1); the f16 G-buffer
        // can go negative, clamped here for display.
        vec3 p = texture2D(uTexP, vec2(uPick.z, 0.5)).rgb;
        p = uSrgbP ? linear(p) : p;
        albedo = max(albedo + uPick.y * c.a * albedo * (uPick.x * c.a * p - 1.0), 0.0);
    }
    float rockWeight = 0.0; vec3 rockG = vec3(0.0); float coralSelfLit = 0.0;
    float grassQ = -2.0; // A814EDCF up-facing term q; below -1 = not computed (no normal map)
    if (uMode == 2 && uRockBlend) {
        float h = texture3D(uRockTex, vec3(fract(vUV)*uRockScale0.xy, 0.125)).r;
        if (uRockSrgb.x > 0.5) h = linear(vec3(h)).r;
        float m = 1.0 - clamp((1.0-vRockAlpha)*(6.0-5.0*h), 0.0, 1.0);
        float target = m == 0.0 ? (uRockP.w == 0.0 ? 1.0 : 0.0) : pow(abs(m), uRockP.w);
        rockWeight = vRockAlpha + uRockP.z * (target-vRockAlpha);
        if (rockBreakup) {
            // A3DAA047 rel276-732: the only colour is one _c sample at native world (x, z) / T.
            // The level viewer's position is world space; the model viewer's is model space.
            if (uHasC) { vec3 cw = texture2D(uTexC, vTintWorldPos.xz * uRockBreakup.y).rgb; albedo = uSrgbC ? linear(cw) : cw; }
        } else {
            vec3 c2 = texture3D(uRockTex, vec3(fract(vUV)*uRockScale0.zw, 0.375)).rgb;
            if (uRockSrgb.y > 0.5) c2 = linear(c2);
            albedo = mix(albedo, c2, rockWeight);
            vec3 tinted = clamp(pow(abs(uRockTint*albedo), vec3(uRockP.x)), 0.0, 1.0);
            albedo = mix(albedo, tinted, uRockP.y);
        }
        vec3 g2 = texture3D(uRockTex, vec3(fract(materialUV)*uRockScale1.xy, 0.625)).rgb;
        if (uRockSrgb.z > 0.5) g2 = linear(g2);
        vec3 g1 = texture2D(uTexG, materialUV).rgb; if (uSrgbG) g1 = linear(g1);
        rockG = mix(g1, g2, rockWeight);
    }
    vec2 tintWorldUV = vUV; float tintDetailMask = 1.0;
    if (uMode == 2 && uTintVariant >= 3) {
        // 69424FA0 cached Fragment SPIR-V: native Y-up, dominant geometry normal projection.
        vec3 wn = normalize(vTintWorldNrm); if (!gl_FrontFacing) wn = -wn;
        vec3 wp = vTintWorldPos + uTintWorldOrigin; vec3 an = abs(wn);
        if (an.x >= an.y && an.x >= an.z) tintWorldUV = vec2(-sign(wn.x) * wp.z, -wp.y);
        else if (an.y >= an.x && an.y >= an.z) tintWorldUV = vec2(wp.x, sign(wn.y) * wp.z);
        else tintWorldUV = vec2(sign(wn.z) * wp.x, -wp.y);
        tintWorldUV *= uTintDetailP.x;
        float d = uHasTintDetail ? texture2D(uTexTintDetail, tintWorldUV).r : 0.5;
        if (uSrgbTintDetail) d = linear(vec3(d)).r;
        tintDetailMask = clamp(1.25 * clamp(5.0 * d - 0.5, 0.0, 1.0), 0.0, 1.0);
    }
    if (uMode == 2 && uHasC && uTint) {
        // mo_gbl_color_tint_01 writer: lerp(B', A', m), A' = c + m(sat((A c)^pA) - c),
        // B' = c + wB(1 - kB h)(sat((B c)^pB) - c), m = wA h.
        float h = uHasH ? texture2D(uTexH, materialUV).r : 0.0;
        float m = uTintM * h, w = uTintP.z * (1.0 - uTintP.w * h);
        vec3 ta = clamp(pow(max(abs(uTintA * albedo), vec3(1e-8)), vec3(uTintP.x)), 0.0, 1.0);
        vec3 tb = clamp(pow(max(abs(uTintB * albedo), vec3(1e-8)), vec3(uTintP.y)), 0.0, 1.0);
        vec3 a2 = albedo + m * (ta - albedo), b2 = albedo + w * (tb - albedo);
        albedo = b2 + m * (a2 - b2);
        if (uTintVariant >= 3) {
            vec3 low = 2.0 * albedo * tintDetailMask;
            vec3 high = 1.0 - 2.0 * (1.0 - albedo) * (1.0 - tintDetailMask);
            albedo = mix(high, low, vec3(lessThan(albedo, vec3(0.5))));
        }
        if (uTintVariant != 0) albedo *= 1.0 + uTintPaletteBlend * (uTintPalette - 1.0);
    }
    if (uMode == 2 && uVehicle) { // EB1AC2CD rel 628-828; both 1D palettes use UV0.x
        vec3 p1 = uHasP ? texture2D(uTexP, vec2(vUV.x, 0.5)).rgb : vec3(1.0);
        vec3 p2 = uHasVehicleP2 ? texture2D(uTexVehicleP2, vec2(vUV.x, 0.5)).rgb : vec3(1.0);
        p1 = uSrgbP ? linear(p1) : p1; p2 = uSrgbVehicleP2 ? linear(p2) : p2;
        float d = abs(1.00100004673 - clamp(dot(N, V), 0.0, 1.0));
        float f = pow(d, 1.20000004768);
        vec3 a = uVehicleA * p1, b = uVehicleB * p2;
        vec3 paint = albedo * (1.0 + uVehicleP.x * (a + 2.0 * f * (b - a) - 1.0))
                     * (1.0 - uVehicleP.y * 1.20000004768 * d);
        float mask = uHasH ? texture2D(uTexH, vUV).r : 0.0;
        albedo = clamp(albedo + mask * (paint - albedo), 0.0, 1.0);
    }
    float archSelfLit = 0.0;
    if (uMode == 2 && uArchSequence) { // AAED778C rel 572-744, CB table 1
        float h = uHasH ? texture2D(uTexH, vUV).r : 0.0;
        float mask = uHasP ? texture2D(uTexP, vUV).r : 0.0;
        float hp = h == 0.0 ? (uArchP.w == 0.0 ? 1.0 : 0.0) : pow(abs(h), uArchP.w);
        float q = uHasSequence ? texture2D(uTexSequence, vec2(uArchPhase, 0.5)).r : 0.0;
        albedo = clamp(uArchColour * (hp + 0.5 * uArchP.y * h), 0.0, 1.0);
        archSelfLit = 5.0 * q * hp * uArchP.x * (uArchP.z + mask);
    }
    vec2 glowParallaxUV = vUV;
    vec4 bngG = uHasG ? texture2D(uTexG, vUV) : vec4(0.0);
    vec3 bngGl = uSrgbG ? linear(bngG.rgb) : bngG.rgb;
    float bngSelfLit = bngGl.b * uK;
    float bngRimA = 0.0, bngRimB = 0.0;
    if (uBngKind == 1) albedo *= vec3(1.0) + bngGl.b * (uBngColour - vec3(1.0));
    if (uBngKind == 4) bngSelfLit = uK * albedo.r * (1.0 + bngGl.b * (uBngColour.r - 1.0));
    // A5343A0C: rim from the interpolated geometry normal, before the tangent map. 14B1CC68: _m.G * K.
    if (uBngKind == 7) bngRimB = pow(abs(1.00100004673 - clamp(dot(N, V), 0.0, 1.0)), uBngP.y);
    vec4 bngM = uHasH ? texture2D(uTexH, vUV) : vec4(0.0);
    if (uBngKind == 9 || uBngKind == 10) bngSelfLit = bngM.g * uK;
    vec3 anisoT = vec3(0.0), anisoB = vec3(0.0);
    if (uBngKind == 5) {
        // 33C21955 lobe axes: T is the interpolated vertex tangent, normalised but not re-orthogonalised; B = N x T on the
        // geometry normal (its sign does not reach the lobe). Without a decoded tangent the UV-derivative tangent stands in.
        vec3 t = vTangent;
        if (dot(t, t) <= 0.0) {
            vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
            t = cross(dp2, N) * du1.x + cross(N, dp1) * du2.x;
        }
        if (dot(t, t) < 1e-20 || dot(cross(N, t), cross(N, t)) < 1e-20) t = abs(N.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        anisoT = normalize(t); anisoB = normalize(cross(N, anisoT));
    }
    if (uMode == 2 && uHasN && !uArchSequence && !uVehicle) {
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
        if ((uBngKind == 5 || uBngKind == 8 || uBngKind == 12) && dot(vTangent, vTangent) > 0.0) {
            // 33C21955, 76C79AA4 and 67F6CCC3 read the vertex tangent and its stored bitangent sign h (position w, as in bindings.py):
            // h * cross(N, T) points along -grad v, and B here is +grad v.
            vec3 Tv = vTangent - N * dot(N, vTangent);
            if (dot(Tv, Tv) > 1e-12) {
                vec3 Bv = cross(N, normalize(Tv));
                T = normalize(Tv); B = -sign(vTangentSign) * Bv; scale = 1.0;
            }
        }
        vec2 rg = texture2D(uTexN, materialUV).rg * 2.0 - 1.0;
        if (uTwoColorMetal) rg *= clamp(uMetalP.w, 0.0, 1.0);
        if (uHair) rg *= uHairP.w;   // 94CE8CCE: x, y = 0.3 (2 RG - 1) at the close-range fade s = 1
        float z = sqrt(max(0.0, 1.0 - dot(rg, rg)));
        if (uTwoColorMetal) z = 1.0 - dot(rg, rg); // 1012E99D: source fade 2, not a square root
        if (uBngKind > 0 || uLinearZ) z = 1.0 - dot(rg, rg);
        if (uSkinKind > 0) z = 1.0 - dot(rg, rg); // forward skin shaders F0CD85FF/BED06840: z = 1 - x*x - y*y
        if (uGlowKind > 0) z = 1.0 - dot(rg, rg); // 2685144F / CA81B14F normal z weight
        if (uGlowKind == 1) { // geometry TBN, before the normal map; close-range fade s=2
            float face = gl_FrontFacing ? 1.0 : -1.0;
            glowParallaxUV += uGlowP.x * face * vec2(dot(V, normalize(T)), -dot(V, normalize(-B)));
        }
        if (uParallaxNormal) z = 1.0 - dot(rg, rg); // rel1660-1680
        if (uFoliage || (uLeafColour && uLeafP.z > 0.5)) z = 1.0 - dot(rg, rg); // native normal, s=2; engine fade omitted
        if (uZaFresnel) z = 1.0 - dot(rg, rg); // E08357DC normal z weight, close-range fade s=2
        if (uHair) z = 1.0 - dot(rg, rg);      // 94CE8CCE normal z weight
        if (uTintVariant != 0) {
            z = 1.0 - dot(rg, rg); // native close-range normal, CB0[95]=1
            if ((uTintVariant == 2 && uHasTintDetail) || (uTintVariant == 4 && uHasP)) {
                vec2 d = uTintVariant == 2 ? texture2D(uTexTintDetail, materialUV * uTintDetailP.x).rg
                                         : texture2D(uTexP, tintWorldUV).rg;
                d = (d * 2.0 - 1.0) * clamp(uTintDetailP.y, 0.0, 1.0);
                float dz = 1.0 - dot(d, d);
                rg = rg * dz + 0.5 * z * d; z *= dz; // 63419EE2 / A7C802B8
            }
        }
        // Image "up" is decreasing t (top row first), so the bitangent is -B.
        if (uRockBlend || uGrassBlend || uMudBlend || uCoralBlend || uSedKind != 0) z = 1.0 - dot(rg, rg);
        vec3 baseN = normalize(T * scale * rg.x - B * scale * rg.y + N * z);
        if (uBngKind == 3 || uBngKind == 6 || uBngKind == 8 || uBngKind == 9 || uBngKind == 12) {
            float rim = 1.00100004673 - clamp(dot(baseN, V), 0.0, 1.0);
            bngRimA = pow(abs(rim), uBngP.x);
            bngRimB = pow(abs(rim), uBngP.y);
        }
        if ((uBngKind == 2 || uBngKind == 3 || uBngKind == 6 || uBngKind == 8 || uBngKind == 9 || uBngKind == 10 || uBngKind == 11 || uBngKind == 12) && uHasBngDetail) {
            // F3DCD431/F087BE8D/F8161C61: detail xy masked by _g.a^2 (emissive/specfresnel), _g.B (fresnel).
            // 14B1CC68 / E680AA40: _m.R; 76C79AA4 and 67F6CCC3: _c.a. The close-range fade CB0[95] (1 - s) is taken as 1.
            float mask = (uBngKind == 3 || uBngKind == 11) ? bngGl.b : (uBngKind == 9 || uBngKind == 10) ? bngM.r : (uBngKind == 8 || uBngKind == 12) ? c.a : bngG.a * bngG.a;
            vec2 drg = (texture2D(uTexBngDetail, vUV * uBngDetail.xy).rg * 2.0 - 1.0) * mask;
            float dz = 1.0 - dot(drg, drg);
            rg = rg * dz + drg * z * uBngDetail.z;
            z *= dz;
        }
        if (uSkinKind == 1 && uHasBngDetail && uSkinC.y > 0.0) {
            // F0CD85FF: w = blend * _g.B; N = (x1 z2 + w z1 x2, y1 z2 + w z1 y2, z1 z2), second map at UV0 * scale.
            vec2 drg = texture2D(uTexBngDetail, vUV * uSkinC.y).rg * 2.0 - 1.0;
            float dz = 1.0 - dot(drg, drg);
            rg = rg * dz + drg * z * (uSkinC.z * bngGl.b);
            z *= dz;
        }
        if (uMode == 2 && uGrassBlend) {
            // A814EDCF q = sigma * N'.y / |N'|: the same tangent-space normal in the native Y-up world frame
            // (derivative frame of vTintWorldPos); front face is taken from the flipped normal.
            vec3 wn = normalize(vTintWorldNrm); if (!gl_FrontFacing) wn = -wn;
            vec3 wp1 = dFdx(vTintWorldPos), wp2 = dFdy(vTintWorldPos);
            vec3 q2 = cross(wp2, wn), q1 = cross(wn, wp1);
            vec3 wT = q2 * du1.x + q1 * du2.x, wB = q2 * du1.y + q1 * du2.y;
            float ws = inversesqrt(max(max(dot(wT, wT), dot(wB, wB)), 1e-20));
            grassQ = normalize(wT * ws * rg.x - wB * ws * rg.y + wn * z).y;
        }
        if (uCoralBlend) {
            // 35571F99 MRT0: the rock _n (UV0), the wavy and the coral normal, each x, y = 2 RG - 1, z = 1 - x*x - y*y, in one frame;
            // N = lerp(lerp(wavy, coral, paint.y), rock, m) with m from the cma red and paint.x (engine normal strength and close-range fade taken as 1).
            vec2 paintC = vGroundBlend.xy + (1.0 - vGroundBlend.z) * uCoralPaint;
            float mC = clamp((CORAL(6, vUV).r - (paintC.x - uCoralA.x)) / uCoralA.x, 0.0, 1.0);
            vec2 rW = CORAL(0, vUV).rg * 2.0 - 1.0, rC = CORAL(1, vUV).rg * 2.0 - 1.0;
            vec3 nR = normalize(T * scale * rg.x - B * scale * rg.y + N * z);
            vec3 nW = normalize(T * scale * rW.x - B * scale * rW.y + N * (1.0 - dot(rW, rW)));
            vec3 nC = normalize(T * scale * rC.x - B * scale * rC.y + N * (1.0 - dot(rC, rC)));
            N = normalize(mix(mix(nW, nC, paintC.y), nR, mC));
        } else if (uSedKind == 1) {
            // 0440BD68 MRT0: N = lerp(mapped _n, slag normal, w), w = sat((y - CB2[5]) / (CB2[4] - CB2[5])) from the native height; the slag
            // normal is its cube-face tangent normal rotated to native axes (z = 1 - x*x - y*y), normalised, then taken to view space.
            float sw = clamp((vTintWorldPos.y - uSedA.w) / (uSedA.z - uSedA.w), 0.0, 1.0);
            mat3 fc; vec2 suv = sedimentFace(fc);
            vec2 sr = SED(0, suv).rg * 2.0 - 1.0;
            vec3 slag = normalize(vNativeToView * normalize(fc * vec3(sr, 1.0 - dot(sr, sr))));
            N = normalize(mix(normalize(T * scale * rg.x - B * scale * rg.y + N * z), slag, sw));
        } else if (uSedKind == 2) {
            // 2CF602BD MRT0: N = lerp(wall n, cliff n, p) with p the vertex red (squared); both mapped in one frame, strength 1.
            float sp = vGroundBlend.x + (1.0 - vGroundBlend.z) * uSedPaint;
            vec2 rw = SED(1, vUV).rg * 2.0 - 1.0;
            vec3 nCliff = normalize(T * scale * rg.x - B * scale * rg.y + N * z);
            vec3 nWall = normalize(T * scale * rw.x - B * scale * rw.y + N * (1.0 - dot(rw, rw)));
            N = normalize(mix(nWall, nCliff, sp));
        } else if (uMudBlend) {
            // 8A581B9D MRT0: N = lerp(mud n, sand normal, w). The sand normal combines the grain map (x1, y1; UV0 x CB2[10]) and the sand
            // map (x2, y2; UV0 x CB2[9]) as (x1 z2 + k z1 x2, y1 z2 + k z1 y2, z1 z2), k = CB2[2], z = 1 - x*x - y*y; each map is a unit
            // normal in the same frame (engine strength CB0[95] and close-range fade taken as 1 and 0).
            vec2 g1 = texture3D(uRockTex, vec3(fract(vUV * uMudP2.x), 0.7)).rg * 2.0 - 1.0;
            vec2 g2 = texture3D(uRockTex, vec3(fract(vUV * uMudP2.y), 0.9)).rg * 2.0 - 1.0;
            float z1 = 1.0 - dot(g1, g1), z2 = 1.0 - dot(g2, g2);
            vec3 sandC = vec3(g1 * z2 + uMudP2.z * z1 * g2, z1 * z2);
            vec3 nMud = normalize(T * scale * rg.x - B * scale * rg.y + N * z);
            vec3 nSand = normalize(T * scale * sandC.x - B * scale * sandC.y + N * sandC.z);
            N = normalize(mix(nMud, nSand, mudWeight()));
        } else if (uRockBlend) {
            vec2 r2 = texture3D(uRockTex, vec3(fract(materialUV)*uRockScale1.zw, 0.875)).rg*2.0-1.0;
            vec3 n2 = normalize(T*scale*r2.x - B*scale*r2.y + N*(1.0-dot(r2,r2)));
            N = normalize(mix(baseN, n2, rockWeight));
        } else N = normalize(T * scale * rg.x - B * scale * rg.y + N * z);
    }
    if(uMode==2 && uParallaxNormal && uTintVariant==0 && dot(pomT,pomT)>0.0 && uHasN) {
        vec2 xy=texture2D(uTexN,materialUV).rg*2.0-1.0;
        N=(gl_FrontFacing?1.0:-1.0)*normalize(pomT*xy.x+pomB*xy.y+pomN*(1.0-dot(xy,xy)));
    }
    if (uMode == 2 && uGrassBlend) {
        // A814EDCF: w = sat((q - c/2)/(1 - c)); albedo = lerp(R, lerp(G, B, w), w) with R rock and G tile colour at UV0 times
        // CB2[6] and CB2[1], B the breakup colour at native world (x, z) / CB2[4]; F0 and gloss inputs lerp(API8, API9, w).
        if (grassQ < -1.5) { vec3 gn = normalize(vTintWorldNrm); if (!gl_FrontFacing) gn = -gn; grassQ = gn.y; }
        float gw = clamp((grassQ - 0.5 * uGrassP.x) / (1.0 - uGrassP.x), 0.0, 1.0);
        vec3 rockC = texture3D(uRockTex, vec3(fract(vUV * uGrassP.z) * uRockScale0.xy, 0.125)).rgb;
        vec3 tileC = texture3D(uRockTex, vec3(fract(vUV * uGrassP.y) * uRockScale0.zw, 0.375)).rgb;
        if (uRockSrgb.x > 0.5) rockC = linear(rockC);
        if (uRockSrgb.y > 0.5) tileC = linear(tileC);
        vec3 breakC = uHasC ? texture2D(uTexC, vTintWorldPos.xz * uGrassP.w).rgb : vec3(0.0);
        if (uSrgbC) breakC = linear(breakC);
        albedo = mix(rockC, mix(tileC, breakC, gw), gw);
        vec3 g8 = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) g8 = linear(g8);
        vec3 g9 = texture3D(uRockTex, vec3(fract(vUV * uGrassP.y) * uRockScale1.xy, 0.625)).rgb;
        if (uRockSrgb.z > 0.5) g9 = linear(g9);
        rockG = mix(g8, g9, gw);
    }
    if (uMode == 2 && uCraterBlend) {
        // E22E4D93: V = the keyed paint alpha squared (the vertex program squares all four paint channels), and vertices without a key
        // hold 0 in the game's per-vertex paint array (found in the capture), so V = 0 there;
        // albedo = lerp(crater colour at UV0 x CB2[4], grass breakup colour at native world (x, z) / CB2[3], V);
        // F0 and the gloss input = lerp(g at UV0, g at UV0 x CB2[1], V). The self-lit term is 0 and the normal is the material's.
        float cv = vGroundBlend.z > 0.5 ? vRockAlpha : uCraterP.z;
        vec3 craterC = texture3D(uRockTex, vec3(fract(vUV * uCraterP.w) * uRockScale0.xy, 0.5)).rgb;
        if (uRockSrgb.x > 0.5) craterC = linear(craterC);
        vec3 breakC = uHasC ? texture2D(uTexC, vTintWorldPos.xz * uCraterP.x).rgb : vec3(0.0);
        if (uSrgbC) breakC = linear(breakC);
        albedo = mix(craterC, breakC, cv);
        vec3 gc1 = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) gc1 = linear(gc1);
        vec3 gc2 = uHasG ? texture2D(uTexG, vUV * uCraterP.y).rgb : vec3(0.0); if (uSrgbG) gc2 = linear(gc2);
        rockG = vec3(mix(gc1.r, gc2.r, cv), mix(gc1.g, gc2.g, cv), 0.0);
    }
    if (uMode == 2 && uMudBlend) {
        // 8A581B9D: weight w (mudWeight); albedo = lerp((1 - CB2[5]) mud colour at UV0 x CB2[7], breakup colour at native world
        // (x, z) / CB2[8], w); F0 = lerp(CB2[3] sat(0.3 + 0.3 CB2[11]) mud g.G, sand g.G at UV0 x CB2[4], w);
        // gloss input = lerp(CB2[0] mud g.R, sand g.R, w); the normal is mixed in the tangent branch above.
        float mw = mudWeight();
        vec3 mudC = texture3D(uRockTex, vec3(fract(vUV * uMudP1.y) * uRockScale0.zw, 0.3)).rgb;
        if (uRockSrgb.y > 0.5) mudC = linear(mudC);
        vec3 sandC = uHasC ? texture2D(uTexC, vTintWorldPos.xz * uMudP0.z).rgb : vec3(0.0);
        if (uSrgbC) sandC = linear(sandC);
        albedo = mix(mudC * uMudP0.w, sandC, mw);
        vec3 gm = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) gm = linear(gm);
        vec3 gs = texture3D(uRockTex, vec3(fract(vUV * uMudP1.x) * uRockScale1.xy, 0.5)).rgb;
        if (uRockSrgb.z > 0.5) gs = linear(gs);
        rockG = vec3(mix(uMudP1.z * gm.r, gs.r, mw), clamp(mix(uMudP1.w * gm.g, gs.g, mw), 0.0, 1.0), 0.0); // F0 above 1 (mud g.G x 4.5 reaches 2) is clamped for display
    }
    if (uMode == 2 && uCoralBlend) {
        // 35571F99 MRT1/MRT2 (pass 0): m = sat((cma.r - (p.x - CB2[13])) / CB2[13]) with p the vertex red and green (squared in the vertex stage);
        // albedo = sat(caustic + lerp(lerp(wavy, coral, p.y), rock, m)); F0 = lerp(CB2[11] lerp(rock g, sand g, p.y).G, CB2[1] coral g.G, m),
        // gloss input = lerp(CB2[12] lerp(rock g, sand g, p.y).R, CB2[2] coral g.R, m). The self-lit mask is coral c .R (K = 1: the writer's MRT1 alpha is 0.2 log2(1 + c .R)).
        vec2 paintC = vGroundBlend.xy + (1.0 - vGroundBlend.z) * uCoralPaint;
        float mC = clamp((CORAL(6, vUV).r - (paintC.x - uCoralA.x)) / uCoralA.x, 0.0, 1.0);
        vec3 coralC = uHasC ? texture2D(uTexC, vUV).rgb : vec3(0.0); if (uSrgbC) coralC = linear(coralC);
        coralSelfLit = coralC.r;
        // Caustic: three world-planar noise images at (y, z), (z, x), (x, y), blended by the native normal weights max(7 |n| - 1.4, 0).
        vec3 cwp = vTintWorldPos, cwn = abs(normalize(vTintWorldNrm));
        vec3 cw = max(7.0 * cwn - 1.4, vec3(0.0)); cw /= max(cw.x + cw.y + cw.z, 1e-6);
        vec3 qa = (cwp + uCoralScroll[0] * uCoralA.w) * uCoralNoise.x;
        vec3 qb = (cwp + uCoralScroll[1] * uCoralA.w) * uCoralNoise.y;
        vec3 qc = (cwp + uCoralScroll[2] * uCoralA.w) * uCoralNoise.z;
        float nBlur = cw.x * CORAL(7, qa.yz).r + cw.y * CORAL(7, qa.zx).r + cw.z * CORAL(7, qa.xy).r;
        float nNoise = cw.x * CORAL(8, qb.yz).r + cw.y * CORAL(8, qb.zx).r + cw.z * CORAL(8, qb.xy).r;
        float nSmoke = cw.x * CORAL(9, qc.yz).r + cw.y * CORAL(9, qc.zx).r + cw.z * CORAL(9, qc.xy).r;
        float cTop = uCoralA.y, cLow = uCoralA.y - uCoralA.z;
        float cFade = cwp.y > cLow ? (cTop - clamp(cwp.y, cLow, cTop)) / uCoralA.z : 1.0;
        float caustic = cFade * clamp(0.952381 * nSmoke + 0.047619, 0.0, 1.0)
                      * clamp(0.0472 - pow(abs(nBlur - nNoise), 1.52), 0.0, 1.0);
        albedo = clamp(mix(mix(CORAL_LIN(2, vUV), coralC, paintC.y), CORAL_LIN(3, vUV), mC) + vec3(caustic), 0.0, 1.0);
        vec3 gA = CORAL_LIN(4, vUV), gB = CORAL_LIN(5, vUV);
        vec3 gC = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) gC = linear(gC);
        rockG = vec3(mix(uCoralB.w * mix(gA.r, gB.r, paintC.y), uCoralB.y * gC.r, mC),
                     mix(uCoralB.z * mix(gA.g, gB.g, paintC.y), uCoralB.x * gC.g, mC), 0.0);
    }
    if (uMode == 2 && uSedKind == 1) {
        // 0440BD68 MRT1/MRT2: albedo = lerp(overlay(gradient(g, g), _c), slag gma(slag cma R, tangent y), w); g = sat(d / (40 lerp(cma B, R, e) +
        // CB2[2] - CB2[1])) with d = y - CB2[1], e = sat(d / (CB2[2] - CB2[1])), cma the noise at 0.005 (x, z). F0 = CB2[3] (1 - w) _g.G and the gloss
        // input CB2[0] (1 - w) _g.R. Sampler addressing is the viewer's repeat; the gradient images are one texel high.
        float sy = vTintWorldPos.y;
        float sw = clamp((sy - uSedA.w) / (uSedA.z - uSedA.w), 0.0, 1.0);
        float sd = sy - uSedA.x;
        vec3 cmaN = SED_LIN(1, vTintWorldPos.xz * 0.005);
        float se = clamp(sd / (uSedA.y - uSedA.x), 0.0, 1.0);
        float sg = clamp(sd / (40.0 * (cmaN.b + se * (cmaN.r - cmaN.b)) + uSedA.y - uSedA.x), 0.0, 1.0);
        mat3 fc; vec2 suv = sedimentFace(fc);
        vec3 gma = SED_LIN(4, vec2(SED_LIN(3, suv).r, sedimentTangentY()));
        albedo = mix(overlayBlend(SED_LIN(2, vec2(sg)), albedo), gma, sw);
        vec3 gS = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) gS = linear(gS);
        rockG = vec3(uSedB.x * (1.0 - sw) * gS.r, uSedB.y * (1.0 - sw) * gS.g, 0.0);
    }
    if (uMode == 2 && uSedKind == 2) {
        // 2CF602BD MRT1/MRT2: p = vertex red (squared); colour = lerp(wall c, cliff c, p); the gloss input gl = sat(lerp(CB2[5] wall g.R, CB2[4] cliff g.R, p));
        // albedo = overlay(ramp(u, 1 - 2^(-11 sqrt(gl))), colour) with u = h + CB2[1] cma + sat(2 h - 0.5) (CB2[2] - CB2[1]) cma, h = y / CB2[6],
        // cma the noise at (x, z) / CB2[0]. F0 = CB2[3] cliff g.G; the gloss is sqrt(gl).
        float sp = vGroundBlend.x + (1.0 - vGroundBlend.z) * uSedPaint;
        float cma = SED_LIN(2, vTintWorldPos.xz / uSedA.x).r;
        float sh = vTintWorldPos.y / uSedA.w;
        float su = sh + uSedA.y * cma + clamp(2.0 * sh - 0.5, 0.0, 1.0) * (uSedA.z * cma - uSedA.y * cma);
        vec3 gWall = SED_LIN(0, vUV);
        vec3 gCliff = uHasG ? texture2D(uTexG, vUV).rgb : vec3(0.0); if (uSrgbG) gCliff = linear(gCliff);
        float gl = clamp(uSedB.z * gWall.r + sp * (uSedB.y * gCliff.r - uSedB.z * gWall.r), 0.0, 1.0);
        float sv = 1.0 - exp2(-11.0 * sqrt(gl));
        albedo = overlayBlend(SED_LIN(4, vec2(su, sv)), mix(SED_LIN(3, vUV), albedo, sp));
        rockG = vec3(gl, uSedB.x * gCliff.g, 0.0);
    }
    if (uMode == 2 && uLeafColour && uHasCma) {
        // 0476D929 / CDD7CD94: F = (1.001 - sat(N.V))^CB2[0]; L = S * mix(c.rgb, cma.r, F); (Novalis material S; global literal 0.5)
        // albedo = sat(cmb < 0.5 ? 2 cmb L : 1 - 2 (1 - cmb)(1 - L)). Novalis uses geometry normal; global bushes use the pass-0 mapped normal.
        float ndv = clamp(dot(uLeafP.z > 0.5 ? N : normalize(vNrm), V), 0.0, 1.0);
        float fresnel = pow(1.00100004673 - ndv, uLeafP.x);
        float cma = texture2D(uTexCma, materialUV).r;
        if (uSrgbCma) cma = linear(vec3(cma)).r;
        vec3 leaf = uLeafP.y * mix(albedo, vec3(cma), fresnel);
        vec3 cmb = uLeafPalette;
        albedo = clamp(mix(2.0 * cmb * leaf, 1.0 - 2.0 * (1.0 - cmb) * (1.0 - leaf), step(0.5, cmb)), 0.0, 1.0);
    }
    if (uMode == 2 && uFresnelTint) {
        // Novalis glow mushroom, pixel program F69ADC40: F = (1.001 - sat(N.V))^E; MRT1 rg = mix(C.rg, _c.rg, F), b = C.b.
        float ndv = clamp(dot(normalize(vNrm), V), 0.0, 1.0);
        float fresnel = pow(1.00100004673 - ndv, uFresnelE);
        albedo = vec3(mix(uFresnelC.r, albedo.r, fresnel), mix(uFresnelC.g, albedo.g, fresnel), uFresnelC.b);
    }
    if (uMode == 2 && uCrateTint) {
        // crate_chunks_damage, writers 32615317 / CB9B3AC2: albedo = _c * tint for m = min(1, |attribute3.w|) >= 0.874 (an intact crate).
        albedo *= uCrateC;
    }
    float skinF = 0.0;
    vec3 skinTinted = vec3(1.0);
    if (uMode == 2 && uSkinKind > 0) {
        // 9AAD640B / 0E6CC87B MRT1: F = (1.001 - sat(N.V))^P; albedo = sat(_c * mix(P_alb, tint, F)); N is the vertex normal.
        float ndv = clamp((gl_FrontFacing ? 1.0 : -1.0) * dot(normalize(vNrm), V), 0.0, 1.0);
        skinF = clamp(pow(abs(1.00100004673 - ndv), uSkinA.w), 0.0, 1.0);
        skinTinted = albedo * mix(vec3(uSkinB.x), vec3(0.745404183864593505859375, 0.644479691982269287109375, 0.60382735729217529296875), skinF);
        albedo = clamp(skinTinted, 0.0, 1.0);
    }
    vec3 metalSpecTint = vec3(1.0);
    float metalRim = 0.0;
    float hairW = 1.0;
    if (uMode == 2 && uHair) {
        // 94CE8CCE: albedo is the material vec3 A (_c is sampled for alpha only); w = 1 - sat((1.001 - |N.V|)^E) on the
        // geometry normal scales the gloss argument and the accumulated specular. ZA's w is taken before the tangent map.
        albedo = uHairA;
        hairW = 1.0 - clamp(pow(abs(1.00100004673 - clamp(dot(normalize(vNrm) * (gl_FrontFacing ? 1.0 : -1.0), V), 0.0, 1.0)), uHairP.x), 0.0, 1.0);
        metalSpecTint = vec3(hairW);
    }
    if (uMode == 2 && uTwoColorMetal) {
        N *= gl_FrontFacing ? 1.0 : -1.0;
        float b = 1.00100004673 - clamp(dot(N, V), 0.0, 1.0);
        float t = pow(b, uMetalP.x); // source t is not clamped
        metalRim = clamp(pow(b, uMetalP.y), 0.0, 1.0);
        metalSpecTint = clamp(uMetalP.z * albedo * mix(uMetalSpecB, uMetalSpecA, t), 0.0, 1.0);
        albedo *= mix(uMetalDiffuseB, uMetalDiffuseA, t);
    }
    if (uBngKind == 3) albedo *= 1.0 + uBngP.x * bngGl.b * bngRimB;
    if (uBngKind == 6) albedo *= 1.0 - bngRimB;
    if (uBngKind == 7 || uBngKind == 12) albedo *= 1.0 + uBngP.x * bngRimB;
    if (uBngKind == 8) albedo *= 1.0 + uBngP.x * c.a * bngRimB;
    if (uBngKind == 9) albedo *= 1.0 + uBngP.x * bngM.r * bngRimB;
    float brightSelfLit = 0.0;
    if (uMode == 2 && uBrightCentre) { // D14A48D7: t = (1.001 - sat(N.V))^e; albedo = _c * (E t + C w (1 - t))
        float t = pow(abs(1.00100004673 - clamp(dot(N, V), 0.0, 1.0)), uBrightP.x);
        vec3 f = uBrightEdge * t + uBrightColour * (uBrightP.y * (1.0 - t));
        brightSelfLit = uK * albedo.r * f.r;
        albedo *= f;
    }
    float zurkonRim = 0.0; vec3 zurkonTint = vec3(1.0);
    if (uMode == 2 && uZurkon) { // 2F0F9452 rel 964-976 / 13220-13552: r = |1.001 - sat(N.V)|, mapped normal
        float r = abs(1.00100004673 - clamp(dot(N, V), 0.0, 1.0));
        zurkonRim = pow(r, uZurkonP.w);
        vec3 zg = uHasG ? texture2D(uTexG, materialUV).rgb : vec3(0.0);
        if (uSrgbG) zg = linear(zg);
        albedo = (1.0 - pow(r, uZurkonQ.x)) * (albedo + uZurkonQ.y * c.a * zg.b * uZurkonGlow);
        if (uZurkonQ.z > 0.5) { // rel 11512-11564: specularColor_c / Rec.709 luma
            vec3 t = uHasH ? texture2D(uTexH, materialUV).rgb : vec3(1.0);
            if (uSrgbZurkonTint) t = linear(t);
            zurkonTint = t / max(dot(t, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
        } else zurkonTint = uZurkonTint;
    }
    vec3 L1 = rigKey(), L2 = rigFill();
    vec3 C1 = keyColour(), C2 = fillColour();
    vec3 ambient = ambientLight(N);
    float glowMask = uHasH ? texture2D(uTexH, vUV).r : 0.0;
    if (uSrgbGlowMask) glowMask = linear(vec3(glowMask)).r;
    if (uMode == 2 && uGlowKind == 1) { // cached %7388-7412: _c.rgb is never sampled
        // Engine's blended environment irradiance is replaced by the viewer ambient.
        albedo = glowMask * (uGlowColour + uGlowP.z * ambient);
    }
    albedo *= parallaxShadowWeight; // source MRT1 shadow AFTER tint, not specular
    vec3 color = deferredDiffuse(N, albedo);
    if (uMode == 2) {
        vec4 g = uHasG ? texture2D(uTexG, materialUV) : vec4(0.0);
        vec3 gl = uSrgbG ? linear(g.rgb) : g.rgb;
        if (uHasG || uVehicle || uBrightCentre || uFlatSurface || uVictorReticle) {
            vec3 F0; float gloss;
            if (uGMode == 1 && uSkinKind == 1) { // 9AAD640B MRT2: grey F0 and gloss, each lerped to its Fresnel form by F
                float sp = uSkinB.z * gl.g, gp = uSkinB.y * gl.r;
                F0 = vec3(min(uSkinA.x, mix(sp, clamp(uSkinA.z * sp, 0.0, 1.0), skinF)));
                gloss = sqrt(clamp(mix(gp, clamp(uSkinA.y * gp, 0.0, 1.0), skinF), 0.0, 1.0));
            } else if (uGMode == 1 && uSkinKind == 2) { // 0E6CC87B MRT2: the grey term times the unclamped tinted albedo
                float sp = uSkinC.x * uSkinB.z * gl.g, gp = uSkinB.w * uSkinB.y * gl.r;
                F0 = clamp(min(uSkinA.x, mix(sp, clamp(uSkinA.z * sp, 0.0, 1.0), skinF)) * skinTinted, 0.0, 1.0);
                gloss = sqrt(clamp(mix(gp, clamp(uSkinA.y * gp, 0.0, 1.0), skinF), 0.0, 1.0));
            } else if (uGMode == 1) {   // skin writer: F0 = grey min(cap 0.5, G), gloss = sqrt(sat(R)) (graph defaults, F term at 0)
                F0 = vec3(min(0.5, gl.g)); gloss = sqrt(clamp(gl.r, 0.0, 1.0));
            } else if (uGMode == 2) {   // basic_normal_gloss, incandescence, saucer colour pick
                F0 = vec3(uSpecScale * gl.g); gloss = sqrt(clamp(uGlossScale * gl.r, 0.0, 1.0));
            } else {                    // coloured F0; gloss = sqrt(sat(scale * a^2)), = a at scale 1
                F0 = uSpecScale * gl; gloss = sqrt(clamp(uGlossScale * g.a * g.a, 0.0, 1.0));
            }
            if (uZaFresnel) { // clamp each scaled rim weight BEFORE multiplying by _g
                F0 = vec3(gl.g * clamp(uSpecScale * zaWeight, 0.0, 1.0));
                gloss = sqrt(clamp(gl.r * clamp(uGlossScale * zaWeight, 0.0, 1.0), 0.0, 1.0));
            }
            if (uHair) { F0 = uHairB * gl.g; gloss = sqrt(clamp(gl.r * clamp(uHairP.y * hairW, 0.0, 1.0), 0.0, 1.0)); }
            if (uBngKind == 6) {
                F0 = vec3(uSpecScale * gl.g * (1.0 + uBngP.z * bngRimA));
                gloss = sqrt(clamp(uGlossScale * (gl.r + bngRimA), 0.0, 1.0));
            }
            if (uVehicle) { F0 = vec3(0.0, 0.0999755859375, 0.0999755859375); gloss = 0.948681201424; } // packed rel 860, AA=1
            if (uBrightCentre) { F0 = vec3(uBrightP.z); gloss = sqrt(clamp(uBrightP.w, 0.0, 1.0)); }
            if (uZurkon) { // rel 980-1052: rim-boosted grey F0 and gloss argument; tint on F0 (the game tints the summed specular)
                F0 = uZurkonP.x * (gl.g + uZurkonP.z * zurkonRim) * zurkonTint;
                gloss = sqrt(clamp(uZurkonP.y * (gl.r + uZurkonP.z * zurkonRim), 0.0, 1.0));
            }
            if (uFlatSurface) { F0 = uFlatSpec.w > 0.5 ? uFlatF0 : vec3(uFlatSpec.x); gloss = sqrt(clamp(uFlatSpec.y, 0.0, 1.0)); }
            if (uVictorReticle) { F0 = uReticleF0; gloss = 0.0; }
            if (uTintVariant >= 3) gloss = sqrt(clamp(uGlossScale * gl.r * 2.0 * tintDetailMask, 0.0, 1.0));
            if (uRockBlend || uGrassBlend || uMudBlend || uCraterBlend || uCoralBlend || uSedKind != 0) { F0 = vec3(uSpecScale*rockG.g); gloss = sqrt(clamp(uGlossScale*rockG.r, 0.0, 1.0)); }
            if (uTwoColorMetal) gloss = sqrt(clamp(uGlossScale * gl.r * (1.0 - metalRim), 0.0, 1.0));
            F0 *= uSpecTint;
            vec3 F90 = clamp(60.0 * F0, 0.0, 1.0);
            float a = pow(2.0, -5.5 * gloss);
            // Two-color T multiplies the accumulated specular lighting after GGX/F90.
            if (uBngKind == 5) { // 33C21955: per-axis gloss g = sqrt(sat(scale _g.R)), alpha = 2^(-5.5 g); P0 tangent, P1 bitangent
                float gT = sqrt(clamp(uBngP.x * gl.r, 0.0, 1.0)), gB = sqrt(clamp(uBngP.y * gl.r, 0.0, 1.0));
                color += metalSpecTint * anisoSpecular(N, V, anisoT, anisoB, F0, exp2(-5.5 * gT), exp2(-5.5 * gB));
            } else color += metalSpecTint * deferredSpecular(N, V, F0, gloss);
        }
        if (uVictorReticle) {
            float sampleR = uHasReticle ? texture2D(uTexReticle, vec2(1.0, 8.0 - 8.0 * uReticleP.x)).r : 0.0;
            float selfLit = exp2(5.0 * (0.20000000298023224 * log2(1.0 + sampleR * uReticleP.y))) - 1.0;
            color += albedo * selfLit; // source deferred self-lit is separate from albedo and presentation amplitude.
        } else if (uGlowKind == 1) { // %7398-7440: mask and offset parallax R, K=0x06F19114
            float p = uHasGlowParallax ? texture2D(uTexGlowParallax, glowParallaxUV).r : 0.0;
            if (uSrgbGlowParallax) p = linear(vec3(p)).r;
            color += albedo * uK * glowMask * (uGlowP.y + p);
        } else if (uGlowKind == 2) { // CA81B14F rel 684-700; attr3.w magnitude frozen to 1
            color += albedo * (uK * albedo.r * glowMask * uGlowP.w);
        } else if (uBngKind == 1 || uBngKind == 2 || uBngKind == 4 || uBngKind == 6 || uBngKind == 9 || uBngKind == 10) color += albedo * bngSelfLit;
        else if (uArchSequence) color += albedo * archSelfLit;
        else if (uBrightCentre) color += albedo * brightSelfLit;
        else if (uZurkon) color += albedo * c.a; // rel 13508-13552: (diffuse light + _c.a) x albedo
        else if (uFlatSurface) color += albedo * uK;
        else if (uCoralBlend) color += albedo * coralSelfLit * uK;
        else if (uHasC) color += albedo * (uSelfLitG ? gl.b : c.a) * uK;
        if (uBasicFlatColor) color += uFlatColour * uBasicFlatEmissionScale;
        if (uFacingGlow) { // 0CD2AAFB rel 12552-12672 (instance flag bit 5 clear: v8 = v9 = 1)
            float f = pow(max(clamp(dot(N, V), 0.0, 1.0) - uFacingGlowQ.x, 0.0), uFacingGlowP.y);
            float a = uFacingGlowP.z * f + uFacingGlowP.w;
            color += uFacingGlowP.x * vec3(2.0 * a * (1.0 + a), uFacingGlowQ.y * f * (1.0 + a), 0.0);
        }
    }
    gl_FragColor = vec4(displayFog(color), (uAlphaOut != 0 && uHasC) ? (uAlphaOut == 2 ? clamp(clamp(c.a, 0.0, 1.0) * uPaneOpacity, 0.0, 1.0) : c.a) : 1.0);
}
"""


# Forward (glass) writers, drawn after the opaque batches with blending and no depth write
# (texture_preview.GRAPH_RULES 'forward'). The decoded material terms are exact; the engine's
# light loop, probes, screen-space reflections and fog are replaced by FRAGMENT's viewer rig
# (same lights and ambient), and colour is tonemapped before blending, not after.
# uKind 1, character_glass 34D5B21C (enm_blarg_space_commando/evidence/glass/CHARACTER_GLASS_DECODE.md):
#   uA = body B.rgb, gloss; uB = tint.rgb, tint scale; uC = alpha exp, env scale k, alpha bias, rim bias;
#   uD.xy = env exp, rim exp. Instance fade b = 0, attr0.w = 1.
# uKind 2, blarg_saucer_glass FEEC00CE (enm_blarg_saucer/evidence/GLASS_DECODE.md):
#   uA = pattern tiling, pattern normal strength, F0 base, gloss; uB.xyz = pick u, rim bias, rim exp.
#   Pattern (_n slot) and palette (_pick) textures; instance fade b = 0, CB0[95] = attr0.w = 1,
#   SSR weight 0, both lighting instance flags (32 diffuse, 64 specular) on.
# uKind 4 with uE.z = 0, water PREVIEW (the glow graph and the pok_uniq_water family fallback; textures.WATER_PRESENTATION),
# not a decode (pok_uniq_water itself has the decoded closure, uE.z = 1, described above GLASS_FRAGMENT):
#   uA = body colour, opacity; uB = F0, normal strength, gloss; uC/uD = tile A/B UV scale.xy, offset.zw
#   applied to native world (x, z). Tiles: _n slot (water_tile_01n) and _pick slot (water_tile_02n).
# uKind 5, bright_glow 93695188 (hero_bright_center_light_glow_variable; no texture, additive, back faces culled):
#   uA = colour C, gain; uB = low colour Clo, sharpness S; uC = dist_k, dist0, blink weight w, amplitude.
#   t = |1.001 - N.V|^(0.2 (1 - S)); x = (1 - dist_k (|eye - p| - dist0)) w gain (1 - t); alpha = sat(x);
#   rgb = 7 amp (Clo + (C - Clo) x^2). Amplitude is CB0[115] (labelled presentation value, as facing_glow).
# uKind 6, eye_cornea A36A97CB (hero_eye_cornea; _n slot hemisphere_flatter_n, _pick slot shared_eye_lens_c; alpha-over, back faces culled):
#   uA = fade start, fade end, power near, power far; uB = reflect base, reflect weight, highlight-normal scale, env-normal scale;
#   uC.x = highlight k (key 0xF8828985). Three normals from the dome map (xy scale 0.555 for Fresnel, uB.z for the highlight
#   lobe, uB.w for the environment), linear z. F = sat(base + (1.001 - sat(N.V))^4); lobe = 4 sat(r.H)^p (1 - fade) with r the
#   mirror of V about the highlight normal, H = normalize(0.49 V + 0.51 L), p lerped power near->far by sat(0.08 |p|), fade =
#   sat((|p| - start) / (end - start)); alpha = sat(lobe + F + 0.06); rgb = env(r_env) (weight + (1.001 - N.V)^4) +
#   (lens.r + 1) lobe (4 - 3 k). L, the engine light term (1), instance terms and the environment roughness are labelled limits.
# Glass writers that share the engine light loop (uKind 1 and 8 to 10): the specular lobe is GGX with Schlick
# Fresnel F = F0 + (sat(60 F0) - F0)(1 - V.H)^5 and the Smith-Schlick visibility k = (0.353553 (alpha + 1))^2
# (glassSpec; constants read from 4FC5703F and 4DF1D438 and present at the same positions in 34D5B21C); the
# viewer rig replaces the light list, shadows, probes and fog (t = 1), and tone mapping precedes the blend.
# uKind 8, basic_glass 4FC5703F (decode: NoRuleDecodes/basic_glass): uA = tint.rgb, rim bias P3; uB = body.rgb, gloss;
#   uC = P8, rim exponent P9. rim = sat(4 (1 - N.V)^P9), alpha = sat(P3 + rim), F0 = sat(T / luma(T)) (P8 + rim^10),
#   rgb = body * L + specular. alpha = sat(alpha0 attr0.w), attr0.w = uD.x = material render-state byte 22 / 255 (the
#   captured draw has 255). Instance fade b = 0, flags 0x61 (diffuse and specular terms on).
# uKind 9, character_glass_02 4DF1D438: uA = body.rgb, gloss; uB = tint.rgb, tint scale; uC = env k, env exponent,
#   alpha floor, alpha exponent; uD = rim colour.rgb, rim exponent; uE = rim multiplier, rim cap, normal U, normal V.
#   X = B (1 + k P E S), P = (1.001 - N.V)^e, S = sat(4 sqrt(1 - N.V)); Q = clamp(m (C + X) (1.001 - sat(N'.V))^r + X, 0, cap);
#   alpha = sat(sat(floor + sat(4 (1 - N.V)^x))); rgb = Q * L + specular with F0 = sat(scale sat(T / luma(T))).
#   N' is the _n normal map (xy = 2t - 1, strength CB0[95] and fade taken as 1 and 0).
# uKind 10, jn_glass E7118623 (read from the shadPS4 IR dump): uA = tint.rgb, rim bias P3; uB = colour C.rgb, weight w;
#   uC = P8, rim exponent P9, gloss. alpha = sat(P3 + rim); rgb = (C + w Env(R)) Ld + sat(T / luma(T)) specular with a grey
#   F0 = P8 + rim^10 inside the lobe (the tint multiplies the finished specular sum, not F0). Env(R) is the program's
#   lod-0 reflection-probe lookup along the reflected view ray (local cubes blended with the global cube), here the viewer
#   environment at its sharpest band; Ld is the diffuse light sum, gated in game by instance flag 0x20 (taken as set).
# uKind 11, wpn_thumper_glove_glass 5226F404 (docs/material-decoding/thumper-glove-glass.md): uA = tint.rgb, rim bias P3;
#   uB = body C.rgb, normal strength; uC = pattern tiling, P8, gloss, rim exponent P9; uD = glow colour K.rgb, amplitude.
#   Patterns_cma (_n slot) at uv * tiling gives the normal (xy = sat(strength) (2t - 1), z weight 1 - x^2 - y^2) and S = its
#   alpha; fx_noisetile02 (_pick slot) at (u/2, v/2) and (u/2, v/2 + 1/2) gives X = sat(0.454545 (n1 + n2) - 0.363636) with
#   CB0[99] = 0. rim = sat(4 (1 - N.V)^P9) from the geometry normal, alpha = sat(sat(X + sat(P3 + rim)) attr0.w),
#   F0 = P8 C S + rim^10, gloss = sat(gloss C.r S), tint k = sat(T / luma(T)). rgb = k specular(F0, N') + K amp (L + X):
#   the light loop is the one of 4FC5703F; amp is CB0[115] as captured in the Novalis frame that draws this glass, and the
#   blend is the captured alpha-over (not the opaque flags word); fog, SSR (instance flag 0x2000 clear) and probes are the rig.
# uKind 13, glass_liquid F0F45D78 (test_liquid_orientation, the Hydrodisplacer liquid; docs/material-decoding/hydrodisplacer-liquid.md):
#   uA = base colour K.rgb (hard-coded in the program), normal strength q (CB0[95], taken as 1); uB = specular tint.rgb
#   (0.3126391, 1, 1), gloss (graph default 1); uC.x = fill (CB2[1], not drawn). The flow normal map (_n slot, API 8) is read at the
#   world XZ of the fragment relative to the model origin, (0.4 gx, 0.466667 gz) and (gx / 3, gz / 3) with gx, gz = -vTintWorldPos.xz
#   (t = CB0[99] = 0), x, y = 2 q (S1 - S2) rg, N' = normalize((1 - x^2 - y^2) N + |y| B + |x| T) with B taken as in uKind 11.
#   rim = sat(4 (1 - N.V)^2), F0 = 1 + rim^10 (grey), gloss alpha = 2^(-5.5 sqrt(gloss)); rgb = K Ld + tint specular (opaque). The alpha
#   test (attribute0.2), the water_cma waterline mask and the fade are not drawn; the light list, probes, shadows, SSR and fog are the viewer rig.
# uKind 15, glass_tank 7EB73491 (hydro_water_tank, the hydro harvester tank glass; docs/material-decoding/hydro-water-tank-glass.md):
#   uA = tint T.rgb, rim bias P3 (CB2[3], graph default 0.25 as captured); uB = body C.rgb, gloss (CB2[8]); uC = f0 base (CB2[7]),
#   rim exponent (CB2[9]); uD.x = attribute0.w (taken as 1). The flow map (_n slot, API 7) is read at the world XZ relative to the
#   model origin, P at (0.1 gx, 0.116667 gz) and Q at (gx / 12, gz / 12) with gx, gz = -vTintWorldPos.xz (t = CB0[99] = 0),
#   x, y = 2 (P - Q) rg, N' = normalize((1 - x^2 - y^2) N + |y| B + |x| T) with B taken as in uKind 13. rim = sat(4 (1 - N.V)^CB2[9])
#   from the geometry normal, a = sat(P3 + rim), alpha = sat(attr0.w sat(1 - (1 - a)(1 - S5.R)(1 - S6.R))) with S5 = cma(UV0) and
#   S6 = cma(1.5 UV0) (_pick slot, R); F0 = sat(T / luma(T)) (CB2[7] + rim^10) (inferred from basic_glass), rgb = C Ld + specular.
#   The blend is the captured alpha-over (not the opaque flags word); the light list, probes, shadows, SSR and fog are the viewer rig.
# uKind 16, warmonger_reticle 4C184DCC (wpn_warmonger_reticle, the Warmonger / Peacemaker sight; docs/material-decoding/
#   warmonger-reticle.md): uA = C.rgb (CB2[0..2]), fresnel exponent (CB2[3]); uB = F0 base (CB2[4]), gloss (CB2[5]), flipbook rate
#   (CB2[6]), t (CB0[99]: 0, or the effect clock); uC = alpha cut-off (attribute0.z), attribute0.w. cma (_pick slot) at UV0 is S5 and,
#   at UV0 turned about (0.5, 0.5) by th = -t/4 + 0.411765 cos 3t, S6; cmb (_n slot) gives S7.R at (0.625 (u - f) - 0.465, 5 (v - f)),
#   f = floor(-8 fract(CB2[6] t)), the scanlines S8.B and S9.B at (u/8, v + 0.285 t) and (u/8, v + 0.508 t), and the mask S10.G at (u/8, v).
#   fres = sat(4 (1 - N.V)^CB2[3]) from the geometry normal; E = sat(0.874 + fres) (1 - 0.6436 (1 - S7 S5.a)(1 - S5.r)(1 - S5.b S6.g))
#   (1 - (1 - S10)(1 - S8)(1 - S9)), discard when sat(E) < cut-off, alpha = sat(attr0.w sat(E)); rgb = (1, 0.473531, 0) (Ld + E)
#   + k specular(F), F = CB2[4] + fres^10, F90 = sat(60 F), k = sat(C / luma(C)). The instance fade is frozen at 0 (as captured at
#   arm's length); the light list, probes, shadows and fog are the viewer rig; the program's RGBA8 MAX pass is not drawn.
# uKind 17, glass_taxi 4E9B2CB3 (gbl_gp_taxi_glass_01, mo_gbl_arch_glass_01; docs/material-decoding/taxi-glass.md), a labelled PREVIEW:
#   uA = tint C.rgb (CB2[0..2]), height weight W (CB2[7]); uB = parallax depth (CB2[14]), fade scale, fade bias (the captured instance
#   record words 63 and 62), alpha cut-off (attribute0.z, 4/255); uC = dense tint D.rgb (CB2[4..6]), reflection weight w (CB2[15]);
#   uD = attribute0.w, gloss scale (CB2[8]), F0 scale (CB2[10]), normal strength CB0[95] (1 as captured). With attribute4.w = 0
#   (captured) alpha = sat(attr0.w sat(W (A + B))), A = H(UV0), B = H(UV0 + off), H = alpha_H.R (_pick slot), off = depth f (1 - fade)
#   (-V.Pu, -V.Pv), f = +1 front / -1 back face, Pu, Pv the unit dP/du and dP/dv from screen derivatives (the game's tangent is
#   -dP/du and its bitangent +dP/dv), fade = sat(view depth uB.y + uB.z); discard when sat(W (A + B)) < uB.w.
#   Colour (decoded; the engine terms are the viewer rig): N' = f normalize(T x + B y + n z) with T = -Pu, B = normalize(n x T)
#   on the +Pv side, (x, y) = 2 CB0[95] (1 - fade) (_n.rg - 0.5) (_n unit), z = 1 - x^2 - y^2; rgb = Ld(N') (lerp(C, D, A) T5 +
#   w E(R)) + specular(N', F0 = CB2[10] _g.g, gloss sat(CB2[8] _g.r)), T5 = the window _c (unit 13), _g on unit 10, R = reflect(-V, N').
#   Ld stands in for the probe ambient, sun and light-list diffuse, E for the local box-projected cubes and probe reflection
#   (windowEnvironment), the lobe for the probe reflection and sun / light specular; no SSR, fog t = 1.
# uKind 18, turret_shield 19D0F1FA (enm_blarg_turret_shield_lg, the turret's energy barrier; docs/material-decoding/turret-barrier.md),
#   a labelled PREVIEW: uA = (K0, K1, A, t) with the material keys CB2[0] (0xEF782F74) and CB2[1] (0x2F7DD4F2), the frame glow
#   amplitude A = CB0[115] (presentation value) and t = CB0[99]; uB = (attribute0.z cut-off, attribute0.w opacity, attribute1.w fog
#   transmittance F = 1, 0). Four images on the window texture units (API 0 noisetile03 = mask, 1 noisetile02 = n1, 2 hex_grid_02 =
#   n2, 3 and 4 = shield_lg_v2 = c, one image at (u, v)). With d = |(u, v - 0.475)|, R = sat(d^1.25), Q1 = min(1, fract(3 (R - t/5))^2)
#   - 0.5, D = sat(0.3 |1 - noise03 - noise02|), Q2 = the same with sat(R + D), ring = sat(0.5 sat(1 - 0.5 sqrt(Q1^2 + 3 Q2^2))),
#   hex = sat(1 - 20 |hex_grid(10 u, 10 v).r|) / 3: s = (ring + hex) sqrt(|1 - u|) + c.r + c.b + sat(4 c.g - 3); Ks = K0 s.
#   rgb = A F Ks (20 K1 + 5) (36, 6.2872, 0.30845), alpha = sat(attribute0.w sat(Ks)), discard when sat(Ks) < attribute0.z. The
#   light list is not read; the game's own fog blend (CB0[112..114], F) is the viewer's fog with F = 1.
# uKind 19, turret_hud 678C5C0E (gdgt_blarg_turret_hud, the turret's targeting display, unlit branch; docs/material-decoding/
#   turret-barrier.md), a labelled PREVIEW: uA = (k, A, t, 0) with k = floor(material key 0x47EDAA94) (0) and A = CB0[115];
#   uB = (cut-off, opacity, fog F = 1, 0). Window units: mask = hex_grid_02 (API 1), n1 = the HUD image (API 2), n2 = hydro_noise_cell_sm
#   (API 3). cov = sat(max(0.05 hx, (1.5 (T.r + T.g) + 5 T.b (1 - ring)) (0.7 + 0.3 N))), hx = (2.857143 hexB + 0.666667 hexA)
#   (0.05 + d), d = |(u, v) - 0.5|, ring = sat(fract(t + d)^0.1), hexA = sat(1 - 2.2222 |H(15.2 u - 0.1, 15.2 v - 0.1)|), hexB =
#   sat(1 - 20 |H(15 u, 15 v)|), N = noise(0.01 u - t/10, v + t/10).r. G = 0.25 + 0.75 sat(1.5 T.g + 5 T.b (1 - ring) + 0.05 hx),
#   rgb = 3 A (5 p + 1) (G^0.1, G, G^100) with p = 0.9 + 0.2 sin(pi t) (k = 0); alpha = sat(attribute0.w cov), discard cov < cut-off.
# uKind 14, window_glass 8DF14766 (jn_glass_parallax_mask, the Novalis windows; docs/material-decoding/novalis-window-glass.md),
#   a labelled PREVIEW (game_equivalence False): uA = reflection tint T.rgb (CB2[8..10]), gloss CB2[3]; uB = parallax depth
#   CB2[11], rim exponent CB2[13], F weight CB2[14], interior weight CB2[15]; uC.x = interior light CB2[16], uC.y = 1 when the
#   interior image is sRGB; uD = painted-glass colour C (CB2[0..2]), glass weight CB2[12]; uE = mask tint Z (CB2[4..6]), sky
#   weight CB2[7]; uWindowP = (CB0[95], instance record dwords 2, 3), the captured presentation inputs of the detail fade.
#   _n unit = interior _c (API 10 alpha height, API 11 colour), _pick unit = glass _g (API 7); WINDOW_GLASS_TEXTURE_UNITS hold
#   the mask (API 5, UV1), window normal (API 6, world UV), detail normal (API 8, UV1) and painted glass _c (API 9, world UV).
#   UV1 is vUV1 (the second UV pair); uHasUV1 = 0 leaves mask = 0 and m2 = 0.
#   Opaque: rgb = (CB2[16] T11.b + Ld) Q + k (sun/rig lobes + E F), Q = Z mask + CB2[15] T11 + CB2[12] C (0.5 + mask)^5 T9
#   (1 + CB2[7] sky), T11 at uv11 = uv - (1 - h*) D, D = CB2[11] f (V.T, -V.B) / (n.V), h* the secant height of
#   int(64 - 48 sat(n.V)) T10.a steps; F = CB2[14] T7.g + rim^10, rim = sat(4 (1 - N.V)^CB2[13]) (geometric normal), gloss
#   g = sat(0.5 + CB2[3] T7.r - 2 mask) at the world UV 0.075 (dominant-axis projection), k = sat(T / luma(T)). Shaded normal
#   N' (lights, environment, sky): T6 (a, b) = rg - 0.5, (a, b, 1 - a^2 - b^2) moved to the projection axis with
#   sigma = f sign(n_axis), normalised to w, (t, bb, nn) = w in the frame (T, B, n); u1 = k (t, bb),
#   k = (sqrt(t^2 + bb^2 + nn^2/4) - nn/2) / max(t^2 + bb^2, 1/256), z1 = 1 - |u1|^2; m2 = S2 (T8.rg - 0.5),
#   S2 = 2 CB0[95] (1 - sat(w rec[3] + rec[2])), w = view depth, z2 = 1 - |m2|^2;
#   N' = normalize(T (z2 u1.x/2 + z1 m2.x) + B (z2 u1.y/2 + z1 m2.y) + n z1 z2), built in the native world frame (T, B from
#   screen derivatives of the world position and UV0, B = h normalize(n x T) as the program builds it from the vertex
#   tangent, h the side of the derivative bitangent; the parallax uses the same frame in view space). Reflection E_c: with
#   the level's probe volume bound (uProbeOn; Level atmosphere lighting with scene effects, nwo/levels/probe_volume.py),
#   the lightgrid cell's selector picks the archive probe cubes (mip 0 only) and blends them with cube 255, for which the
#   viewer environment along R = reflect(-V, N') stands in; the runtime confidence byte is not decoded (0: local probes
#   alone). Without it, E_c is that environment. Ambient: with the lightgrid bound (uGridOn) the program's probe-volume
#   ambient A' at N' from the same 8 corners (windowProbeVolume; confidence 0, so no cube-255 irradiance), else the
#   viewer ambient. Sun: the key light's diffuse and specular are multiplied by the viewer's sun cascades at the fragment
#   (sceneShadow with the geometric normal; the program reads T43.R, the screen shadow of the window surface itself),
#   1 outside the level viewer. The sky term's cube is the viewer environment, ao = 1 (so Wocc = 1 and the light-list
#   factor 0.5 ao + 0.5 = 1), r = 0 (no SSR), no light list.
# uKind 12, ion_tubes 86DDE345 (enm_victor_von_ion_tubes_w_rust; docs/material-decoding/victor-von-ion-tubes.md): uA = tint C
#   (CB2[0..2]) and gain g (CB2[3]); uB.x = amplitude (CB0[115], labelled presentation value); uC = base colour; uD = rim colour.
#   rgb = 2 amp (1 + m) (base + rim F^5 + m C g), m = sat(API6.R + API5.G) from the one electricity image, F = max(N.V - 0.001, 0);
#   uB.y = t = CB0[99] scrolls both bolt samples (game time in seconds: 0 for static renders, the viewer clock when animating);
#   uB.z = c = CB0[107], the dissolve threshold: m = sat((t5 + t6 - c) / max(1e-5, 1 - c)) (a new value each game frame:
#   0 = full streaks for static renders, frame_fade(t) when animating). The captured runtime program (971ff304) also adds c to the
#   sample coordinates: API5 (1 - 2v + t, u/4 + c - t), API6 (2u + sat(0.3 - 0.6c), v/2 + c - t);
#   fog blend 1, CB2[4] = 0, vertex alpha 1 (opaque, back faces culled).
# uKind 4 with uE.z = 1, pok_uniq_water F4D47ECE decoded closure (docs/material-decoding/novalis-water.md; water_surface_uniforms):
#   uA = shallow colour A (CB2[0..2]), opacity (per-instance, labelled 0.4); uB = body colour B (CB2[4..6]), crest colour weight CB2[39];
#   uC = displacement CB2[36], CB2[12], crest scale CB2[14], time (CB0[99]: 0 for static renders, the level clock when running); uD = strengths CB2[15], CB2[17], far factor CB2[47],
#   strength distance CB2[13]; uE = (CB2[36], 1, 1, 0); uW[0] = depth fade CB2[8], grazing power CB2[9], near fade CB2[10], CB2[11];
#   uW[1] = environment scale CB2[40], luminance mix CB2[43], far reflection CB2[46], reflection distance CB2[21];
#   uW[2] = foam scale CB2[45], foam power CB2[33], thickness scale CB2[35], thickness power CB2[34];
#   uW[3] = foam height weights CB2[19], CB2[20], foam UV scales CB2[25], CB2[26]; uW[4] = foam displacements CB2[27], CB2[28];
#   uW[5] = foam scrolls CB2[29..32]. World X/Z are exact (attribute3 is camera minus world); the probe is the viewer environment,
#   SSR weight 0, scene depth (thickness) only where the viewer binds uSceneDepth.
# uKind 20, brain_case AE2B0B81 (enm_telepathipus_brain_case_exterior pass 0; docs/material-decoding/telepathipus-brain-case.md),
#   a labelled PREVIEW: uA = body colour P (CB2[4..6]), t = CB0[99]; uB = grazing tint (CB2[0..2]), tint exponent CB2[13];
#   uC = facing tint (CB2[8..10]), tint scale CB2[14]; uD = gloss scale at _c.a 0 and 1 (CB2[3], CB2[7]), F0 scale at _c.a 0 and 1
#   (CB2[11], CB2[12]); uE = (attribute0.w opacity, normal strength CB0[95] (1 - fade), 0, 0). Window units: mask = _g (API 6, 7),
#   n1 = _n (API 9), n2 = flow normal (API 5), c = _c (API 8). Flow f = q (2 flow(0.3 u - 0.1 t, 0.3 v + 0.025 t).rg - 1),
#   zf = 1 - |f|^2; uv' = uv + o (-T.V, B.V), o = -0.4 _g.b(uv) q f.y; m = q (2 _n(uv').rg - 1), zm = 1 - |m|^2.
#   Rim normal Nr = normalize(T m.x + B m.y + n zm), e = 1.001 - sat(Nr.V); shaded normal
#   Ns = normalize(T (m.x zf + w f.x) + B (m.y zf + w f.y) + n zm zf), w = 3 _g.b zm. Gloss: GGX alpha 2^(-5.5 sqrt(sat(_g.r
#   lerp(CB2[3], CB2[7], _c.a)))); F0 = sat(_g.g lerp(CB2[11], CB2[12], _c.a)), F90 = sat(60 F0); specular tint
#   A = sat(CB2[14] lerp(CB2[8..10], CB2[0..2], e^CB2[13])). Albedo = lerp(lerp(lerp(Bg, P, k), R _c, s), _c, _c.a) with R the
#   hard-coded (0.83577013, 0.16456541, 0.41727373), s = sat((10 e^4)^5), k = sat((|Z - W| - 1) / 3), Bg / Z the scene colour and
#   linear depth behind the fragment, W its own depth. rgb = albedo Ld + A specular. With the frame copies bound (uHasSceneColour,
#   uHasSceneDepth: the model viewer's float-target frames) this is the program's composition; without them k = 1 when no depth is
#   bound, and the blend supplies Bg (alpha = opacity (1 - wbg), wbg = (1 - k)(1 - s)(1 - _c.a), Ld taken as 1 for Bg).
# uKind 21, glass_tinted_spec 39FDC0B9 (dep_arch_glass_panels_01 pass 0, the Deplanetizer dome; docs/material-decoding/
#   deplanetizer-exterior.md), a labelled PREVIEW: uA = tint T.rgb (CB2[0..2]), rim bias P3 (CB2[3]); uB = gloss (CB2[4]), F0 base
#   P8 (CB2[5]), UV scale s (CB2[6]), normal strength CB0[95] (1); uC = attribute0.w (byte 22 / 255), alpha cut-off (attribute0.z,
#   4/255 borrowed from the taxi capture), instance fade (0). _n on the _n unit and _g on the window mask unit (as uKind 17), both at
#   UV0 s. N' = f normalize(T x + B y + n z) in the uKind 17 frame, (x, y) = 2 CB0[95] (1 - fade) (_n.rg - 0.5), z = 1 - x^2 - y^2;
#   rim = (1.001 - sat(N'.V))^0.65, a0 = sat(P3 + rim), discard a0 < cut-off, alpha = sat(attr0.w a0); E = rim^1.678,
#   gloss = sat(lerp(CB2[4], _g.r, E)), F0 = grey lerp(P8, _g.g, E); rgb = T * specular(N', F0, gloss): no diffuse or body term.
#   The specular light loop (light list, sun, probe weighted by F0) is the viewer rig; no SSR, fog t = 1.
# uKind 22, dwarf_star 05C96D48 (dep_gp_dwarf_star_surface_calm_01; same doc), a labelled PREVIEW, opaque and unlit: uA = (A, t, k, 0)
#   with A = CB0[115] (presentation 1/12), t = CB0[99], k = CB2[0]; uB = encoded record colour s.rgb (white), fog transmittance F (1);
#   uC = dissolve P (attribute2.x, 1), cut (attribute0.z, 0), attribute0.w (1). Images: mask unit = T0 fx_noisetile04_n (x, z; z reads 0
#   on the two-channel format), n1 = T1 fx_noise_3channel_01 (x, y), n2 = T2 hydro_noise_flame_05_sm, c = T3 hydro_noise_flame_03_sm,
#   _pick = T4 sun_base_noise_ao_01 (x). s0 = T0(2u + 0.01t, v - 0.03t), s1 = T1(5u + 0.025t, 4v + 0.025t), U = u + 0.04 (s1.x +
#   0.2746773 (s0.x - s1.x)), V = v + 0.04 (s1.y + 0.2746773 (s0.z - s1.y)); n2 = T2(7U - 0.14 + 0.03t, 4.5V - 0.09 - 0.002t),
#   n3 = T3(8U - 0.16 + 0.02t, 5V - 0.1 + 0.005t), n4 = T4(4U - 0.08 + 0.015t, 3V - 0.06 + 0.005t); m = min(1, |min(1, |n3 - n2|) -
#   (0.9 n4 - 0.7)|), b = sat(0.95 - 0.25 m), d = sat(5 (b - (1 - P)) / max(1e-5, P)), discard d < 1 or d < cut; g = sat(|k|^0.4) +
#   0.05 sin(t (5k + 3)); f = (1.001 - sat(N.V))^3; Nc = ((1-m)^(4 - 2.5g), (1-m)^(20 - 15g), (1-m)^(100 - 70g)); Rm = (0.4072402 f^0.1,
#   0.06847817 f^3, 0); E = lerp(Nc, lerp(Rm, Nc, 0.16202937), f); rgb = 3 A (3g + 4) F s E (the fog term (1 - F) fog is the viewer's).
# uKind 23, flat_incandescent FDF7FDFB (basic_flat_color_incandescent, the Deplanetizer hangar glow strips; same doc): uA = colour C
#   (CB2[0..2]), emission scale K3 C.r + K5 (CB2[3], CB2[5]); uB = grey F0 (CB2[4]), gloss (CB2[6]), attribute0.w. rgb = specular(N, F0,
#   alpha 2^(-5.5 sqrt(sat(gloss)))) + C (K3 C.r + K5), no diffuse; alpha = attribute0.w; blend and cull from the flags word (additive).
# uKind 24, decal_gnormal 83652CC4 (mo_decal_gnormal mesh decals, the Deplanetizer dome grime; docs/material-decoding/
#   deplanetizer-exterior.md), read from the shadPS4 IR dump: uA = grey F0 scale CB2 0x62835AF9, gloss scale 0x24F4CA4C, albedo
#   blend K 0xF0A64F9B, albedo power p 0x965B2DCD; uB = record colour s.rgb (instance record vec4 11, white), attribute0.w (byte 22
#   / 255); uC.x = attribute0.z (the alpha cut-off). _c on the window _c unit and _g on the window mask unit, both at UV0.
#   cover = sat(_c.a), discard cover < cut, alpha = sat(cover attr0.w); A = lerp(_c.rgb, sat(|_c.rgb s|^p), K); F0 = grey F0 scale _g.G,
#   gloss = sat(gloss scale _g.R); rgb = A Ld + specular. Pass 0 shades with the G-buffer normal under the decal where it is set;
#   the geometric normal stands in. Light list, probes, shadows, SSR and fog are the viewer rig; blend and cull from the flags word.
# uKind 25, energy_ball DB658C65 (enm_test_dummy_energy_ball, the sphere under enm_test_dummy; docs/material-decoding/
#   test-dummy-energy-ball.md), unlit, alpha-over: uA = (A, t, r, 0) with A = CB0[115], t = CB0[99], r = CB0[107]; uB = fog
#   transmittance F (attribute2.w), cut (attribute0.z), attribute0.w. Images: mask unit = T0 electricity_line_01 (three bolts in R, G,
#   B), n1 and n2 units = T1, T2 test_dummy_energy_ball (x). E = T0(1 - 2v - r, u + r) channel floor(3r) (0 R, 1 G, else B);
#   S = E + T1(0.75u + 0.125, v - 0.25t) + 0.219 T2(u, v - 0.5t + 0.474) + min(1, |1.001 - N.V|); discard sat(S) < cut;
#   alpha = sat(attribute0.w sat(S)); rgb = A F (1 + S) (0.8894421, 5, 4.523306) (the fog term (1 - F) fog is the viewer's).
#   Static values are the test-dummy capture frame's (checked per pixel on its draw); animated, t is the effect clock and r
#   the frame_fade stand-in.
# uKind 26, rcra_arch_glass: the Rift Apart graph gbl_arch_glass (44 materials, e.g. the Nefarious trooper and swarmer domes), read from
#   the forward ps_5_0 program embedded in the graph (docs/rift-apart.md); alpha-over. Units t5..t8 = the graph's slot table in order:
#   t5 = slot A6C3B1D5 (_pick, one scalar), t6 = ABDAD780 base colour c (_window_c), t7 = 7AE34E7A normal (_n, xy), t8 = 6376D191 (_window_g,
#   F0 rgb and gloss a); an unbound unit takes the graph's default texture. cb2 = the graph's defaults overwritten by the material's
#   values: uA = (soft depth flag, emission adapt flag, gloss scale, rim width), uB = (colour k, _g mode, emission, alpha floor),
#   uC.x = the adapted luminance stand-in (RCRA_ADAPTED_LUMINANCE). N' = normalize((1 - x^2 - y^2) N + x T + y B), (x, y) = 2 n.rg - 1;
#   rim = sat(((1 - N'.V)^4 - w / 2) / (w / 2)), pre = max(rim, floor) + t5.r; alpha = sat(pre) (vertex alpha and the alpha override
#   are 1); c' = c (1 + sat(pre) (k - 1)) (the soft depth term is 0 without scene depth); E = emission (1 - rim / 2), times 4 L when
#   the adapt flag is set; F0 = t8.rgb and gloss = sat(a t8.a gloss scale) (mode >= 0.5, else F0 = t8.g, gloss = sat(sqrt(t8.r) scale));
#   GGX alpha = (0.9725 - 0.7514 gloss)^4; rgb = c' (E + Ld) + specular (the program's light list, probes, SSR and fog are the
#   viewer rig, its lobe the shared glass one, not the program's own visibility term and F90 = 1).
GLASS_FRAGMENT = """
#version 120
#extension GL_ARB_shader_texture_lod : enable
uniform sampler2D uWaterHeightA; uniform sampler2D uWaterHeightB; uniform bool uHasWaterHeights;
uniform sampler2D uSceneColour; uniform bool uHasSceneColour;   // copy of the frame's scene colour (uKind 20)
uniform vec4 uW[6];
uniform sampler2D uWaterFoamA; uniform sampler2D uWaterFoamB; uniform bool uHasWaterFoam;
uniform bool uWaterFoamSrgbA; uniform bool uWaterFoamSrgbB;
uniform sampler2D uSceneDepth; uniform bool uHasSceneDepth; uniform vec4 uSceneDepthInfo;   // viewport w, h, near, far
uniform sampler2D uScreenNoiseA; uniform sampler2D uScreenNoiseB;
uniform bool uScreenSrgbN; uniform bool uScreenSrgbA; uniform bool uScreenSrgbB;
uniform int uKind;
uniform vec4 uA; uniform vec4 uB; uniform vec4 uC; uniform vec4 uD; uniform vec4 uE;
uniform sampler2D uTexN; uniform bool uHasN;
uniform sampler2D uTexP; uniform bool uHasP; uniform bool uSrgbP;
uniform sampler2D uTexWindowMask; uniform sampler2D uTexWindowN1; uniform sampler2D uTexWindowN2; uniform sampler2D uTexWindowC;
uniform bool uHasWindowMask; uniform bool uHasWindowN1; uniform bool uHasWindowN2; uniform bool uHasWindowC;
uniform bool uSrgbWindowMask; uniform bool uSrgbWindowC; uniform bool uHasUV1; uniform vec4 uWindowP;
varying vec3 vPos; varying vec3 vNrm; varying vec2 vUV; varying vec2 vUV1;
varying vec3 vTintWorldPos; varying vec3 vTintWorldNrm; varying mat3 vNativeToView;
const float PI = 3.14159265;
vec3 linear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
float sat(float x) { return clamp(x, 0.0, 1.0); }
float screenLinear(float x) { return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4); }
// @lighting
vec3 ggx(vec3 N, vec3 V, vec3 L, vec3 F0, vec3 F90, float a) {
    vec3 H = normalize(L + V);
    float NdL = max(dot(N, L), 0.0), NdV = max(dot(N, V), 1e-4), NdH = max(dot(N, H), 0.0);
    float a2 = a * a, d = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * d * d), k = a * 0.5;
    float G = NdL / (NdL * (1.0 - k) + k) * NdV / (NdV * (1.0 - k) + k);
    vec3 F = F0 + (F90 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    return D * G * F / max(4.0 * NdL * NdV, 1e-4) * NdL;
}
vec3 corneaNormal(vec3 N, vec3 T, vec3 B, float scale, vec2 xy) {   // A36A97CB: linear z, T/B from derivatives (as glass_patterned)
    return normalize(T * scale * xy.x - B * scale * xy.y + N * (1.0 - dot(xy, xy)));
}
// Light-loop lobe of the glass writers: alpha is GGX alpha, F90 = sat(60 F0), k = (0.353553 (alpha + 1))^2.
vec3 ggxGlass(vec3 N, vec3 V, vec3 L, vec3 F0, vec3 F90, float a) {
    vec3 H = normalize(L + V);
    float NdL = max(dot(N, L), 0.0), NdV = max(dot(N, V), 1e-4), NdH = max(dot(N, H), 0.0);
    float a2 = a * a, d = NdH * NdH * (a2 - 1.0) + 1.0, kk = 0.125 * (a + 1.0) * (a + 1.0);
    float DV = a2 / (PI * d * d * (NdV * (1.0 - kk) + kk) * (NdL * (1.0 - kk) + kk));
    vec3 F = F0 + (F90 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    return F * (0.25 * DV * NdL);
}
vec3 glassSpec(vec3 N, vec3 V, vec3 L1, vec3 L2, vec3 C1, vec3 C2, vec3 F0, float a, vec3 ambient) {
    vec3 F90 = clamp(60.0 * F0, 0.0, 1.0);
    return ggxGlass(N, V, L1, F0, F90, a) * C1 + ggxGlass(N, V, L2, F0, F90, a) * C2 + envSpecular(N, V, F0, F90, a, ambient);
}
// Stand-in for the water's reflection probe: the HDRI / Level atmosphere radiance at its sharpest band, else the rig sky.
vec3 waterEnvironment(vec3 R) {
    if (!uLightingEnabled) return vec3(0.0);
    if (uLighting == 1) return prefiltered(uViewToWorld * R, 0.0);
    return ambientLight(R);
}
// Stand-in for the window glass global cube (cube 255, uKind 14): the viewer environment along R at GGX alpha a.
vec3 windowEnvironment(vec3 R, float a) {
    if (!uLightingEnabled) return vec3(0.0);
    if (uLighting == 1) return prefiltered(uViewToWorld * R, sqrt(a));
    return ambientLight(R);
}
// Probe-volume reflection E_c of the window glass (uKind 14; nwo/levels/probe_volume.py is the CPU reference and
// documents the layout): the lightgrid cell's selector (A, mix, B, confidence) picks the level's probe cubes, which are
// the archive probe images (six 128 x 128 faces in a 4 x 2 BC6H tile, mip 0 only) in one atlas texture. Index 255 is the
// global cube, here `sky`. uGridTable / uGridDirQ / uGridInvSize are the lightgrid textures of the scene programs.
#ifndef RC_SCENE_EFFECTS
uniform sampler3D uGridTable; uniform sampler3D uGridDirQ; uniform vec3 uGridInvSize;
#endif
uniform bool uProbeOn; uniform sampler3D uProbeSel; uniform sampler2D uProbeAtlas; uniform vec2 uProbeAtlasGrid;   // probes per row, rows
vec3 probeCube(float index, vec3 d) {   // GCN cube faces: uv = sc / |ma| + 0.5, face f at tile (f mod 4, f / 4)
    vec3 ad = abs(d); float face, major; vec2 st;
    if (ad.x >= ad.y && ad.x >= ad.z) { major = ad.x; face = d.x > 0.0 ? 0.0 : 1.0; st = vec2(d.x > 0.0 ? -d.z : d.z, -d.y); }
    else if (ad.y >= ad.z) { major = ad.y; face = d.y > 0.0 ? 2.0 : 3.0; st = vec2(d.x, d.y > 0.0 ? d.z : -d.z); }
    else { major = ad.z; face = d.z > 0.0 ? 4.0 : 5.0; st = vec2(d.z > 0.0 ? d.x : -d.x, -d.y); }
    vec2 uv = clamp((0.5 * st / major + 0.5) * 128.0, 0.5, 127.5);   // half a texel inside the face
    float row = floor(index / uProbeAtlasGrid.x), col = index - row * uProbeAtlasGrid.x;
    float fy = floor(face / 4.0), fx = face - 4.0 * fy;
    vec2 p = vec2(col * 512.0 + fx * 128.0, row * 256.0 + fy * 128.0) + uv;
    return texture2D(uProbeAtlas, p / (uProbeAtlasGrid * vec2(512.0, 256.0))).rgb;
}
// E = (1 - m) sum w_i [mix_i cube[A_i](R) + (1 - mix_i) cube[B_i](R)] + m sky, m = min(1, sum w_i conf_i), w_i the
// lightgrid corner weights; P, N and R in the native world frame. With the lightgrid bound (uGridOn) the same corners
// give the program's probe ambient A' = sum w_i [B_i + (0.5 + 0.5 d_i.N)(A_i - B_i) + 0.5 S (1 + N.y) C_i]
// (S = CB0[118], the atmosphere's sky-term scale uGridParams.x; m = 0, so A_mix = A_probe; CB0[116] = CB0[117] = 1 as
// captured), returned in `amb` in the viewer's ambient units (times uGridParams.y, the lightgrid's grid-to-ambient
// scale); without valid corners `amb` keeps `viewerAmbient` (nwo/levels/lightgrid.py LightGrid.sample is the CPU
// reference: its light at coverage > 0 is this A').
#ifndef RC_SCENE_EFFECTS
uniform bool uGridOn; uniform sampler3D uGridColour; uniform vec2 uGridParams;
#endif
vec3 windowProbeVolume(vec3 P, vec3 N, vec3 R, vec3 sky, vec3 viewerAmbient, out vec3 amb) {
    amb = viewerAmbient;
    if (!uGridOn && !uProbeOn) return sky;
    vec3 s = P - 0.5, base = floor(s), f = s - base;
    vec3 acc = vec3(0.0), ambAcc = vec3(0.0); float total = 0.0, conf = 0.0;
    for (int i = 0; i < 8; i++) {
        vec3 b = vec3(mod(float(i), 2.0), mod(floor(float(i) * 0.5), 2.0), floor(float(i) * 0.25));
        vec3 cell = base + b, tw = mix(1.0 - f, f, b);
        vec3 tile = floor(cell / 16.0);
        vec4 e = texture3D(uGridTable, (mod(tile, 64.0) + 0.5) / 64.0);
        if (e.a > 0.5) {
            vec3 c = e.rgb * 16.0 + (cell - tile * 16.0);
            vec2 yz = (c.yz + 0.5) * uGridInvSize.yz;
            vec4 qw = texture3D(uGridDirQ, vec3((c.x * 2.0 + 1.5) * uGridInvSize.x * 0.5, yz));
            float v = clamp(8.0 * dot(qw.xyz - 0.5, s - cell) + 16.0 * qw.w - 7.0, 0.0, 1.0);
            float w = max(3.814697265625e-06, tw.x * tw.y * tw.z * v);
            if (uGridOn) {
                vec3 d = texture3D(uGridDirQ, vec3((c.x * 2.0 + 0.5) * uGridInvSize.x * 0.5, yz)).xyz * 2.0 - 1.0;
                float x3 = uGridInvSize.x / 3.0;
                vec3 A = texture3D(uGridColour, vec3((c.x * 3.0 + 0.5) * x3, yz)).rgb;
                vec3 B = texture3D(uGridColour, vec3((c.x * 3.0 + 1.5) * x3, yz)).rgb;
                vec3 C = texture3D(uGridColour, vec3((c.x * 3.0 + 2.5) * x3, yz)).rgb;
                ambAcc += w * (B + (0.5 + 0.5 * dot(d, N)) * (A - B) + 0.5 * uGridParams.x * (1.0 + N.y) * C);
            }
            if (uProbeOn) {
                vec4 sel = texture3D(uProbeSel, vec3((c.x + 0.5) * uGridInvSize.x, yz));
                float ia = floor(sel.r * 255.0 + 0.5), ib = floor(sel.b * 255.0 + 0.5);
                vec3 ca = ia > 254.5 ? sky : probeCube(ia, R);
                vec3 cb = ib == ia ? ca : (ib > 254.5 ? sky : probeCube(ib, R));
                acc += w * mix(cb, ca, sel.g); conf += w * sel.a;
            }
            total += w;
        }
    }
    if (total <= 0.0) return sky;
    if (uGridOn) amb = ambAcc / total * uGridParams.y;
    if (!uProbeOn) return sky;
    return mix(acc / total, sky, min(1.0, conf / total));
}
// One water normal sample: s = q (2 rg - 1), n = normalize(N (1 - s.s) + B s.y + T s.x) (F4D47ECE, no absolute values).
vec3 waterNormal(vec3 N, vec3 T, vec3 B, float q, vec2 rg) {
    vec2 s = q * (rg * 2.0 - 1.0);
    return normalize(N * (1.0 - dot(s, s)) + B * s.y + T * s.x);
}
void main() {
    vec3 N = normalize(vNrm) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(-vPos);
    float ndv = sat(dot(N, V));
    float om = max(1.0 - ndv, 1e-6);          // pow(0, 0) is undefined in GLSL
    vec3 L1 = rigKey(), L2 = rigFill();
    vec3 C1 = keyColour(), C2 = fillColour();
    vec3 color; float alpha;
    if (uKind == 6) { // A36A97CB eye cornea over the eye sphere (see the uKind 6 comment)
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float tb = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
        vec2 nm = uHasN ? texture2D(uTexN, vUV).rg * 2.0 - 1.0 : vec2(0.0);
        vec3 Nf = corneaNormal(N, T, B, tb, 0.555 * nm);
        vec3 Nh = corneaNormal(N, T, B, tb, uB.z * nm);
        vec3 Ne = corneaNormal(N, T, B, tb, uB.w * nm);
        float F4 = pow(abs(1.00100004673 - sat(dot(Nf, V))), 4.0);
        float dist = length(vPos);
        float power = uA.z + sat(0.08 * dist) * (uA.w - uA.z);
        float fade = sat((dist - uA.x) / (uA.y - uA.x));
        vec3 H = normalize(0.49 * V + 0.51 * L1);
        float lobe = 4.0 * pow(sat(dot(reflect(-V, Nh), H)), power) * (1.0 - fade);
        alpha = sat(lobe + sat(uB.x + F4) + 0.06);
        float lens = uHasP ? texture2D(uTexP, vUV).r : 0.0;
        if (uSrgbP) lens = linear(vec3(lens)).r;
        float a = pow(2.0, -5.5);   // presentation roughness of the environment reflection (probe/SSR cone not decoded)
        color = envSpecular(Ne, V, vec3(1.0), vec3(1.0), a, ambientLight(Ne)) * (uB.y + F4)
              + (lens + 1.0) * lobe * (4.0 - 3.0 * uC.x);
    } else if (uKind == 8 || uKind == 10) { // basic_glass 4FC5703F / jn_glass E7118623
        float rim = sat(4.0 * pow(om, uC.y));
        alpha = sat(sat(uA.w + rim) * uD.x);   // attr0.w = material opacity byte 22 / 255
        float luma = max(dot(vec3(0.2126, 0.7152, 0.0722), uA.rgb), 1e-6);
        vec3 k = clamp(uA.rgb / luma, 0.0, 1.0);
        vec3 F0 = (uKind == 8 ? k : vec3(1.0)) * (uC.x + pow(rim, 10.0));
        float gloss = uKind == 8 ? uB.w : uC.z;
        float a = pow(2.0, -5.5 * sqrt(sat(gloss)));
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 S = glassSpec(N, V, L1, L2, C1, C2, F0, a, ambient);
        color = uKind == 8 ? uB.rgb * Ld + S : (uB.rgb + uB.w * waterEnvironment(reflect(-V, N))) * Ld + k * S;
    } else if (uKind == 11) { // wpn_thumper_glove_glass 5226F404 (see the uKind 11 comment)
        float rim = sat(4.0 * pow(om, uC.w));
        vec4 pat = uHasN ? texture2D(uTexN, vUV * uC.x) : vec4(0.5, 0.5, 0.0, 0.0);
        float nA = uHasP ? texture2D(uTexP, vec2(0.5 * vUV.x, 0.5 * vUV.y)).r : 0.0;
        float nB = uHasP ? texture2D(uTexP, vec2(0.5 * vUV.x, 0.5 * vUV.y + 0.5)).r : 0.0;
        float X = sat(0.45454546 * (nA + nB) - 0.36363637);
        alpha = sat(X + sat(uA.w + rim));
        if (uHasN) {   // Patterns_cma RG at uv * tiling, linear z weight (as uKind 2); tangent frame from screen derivatives
            vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
            vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
            vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
            float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
            vec2 xy = sat(uB.w) * (pat.rg * 2.0 - 1.0);
            N = normalize(T * scale * xy.x - B * scale * xy.y + N * (1.0 - dot(xy, xy)));
        }
        vec3 F0 = uC.y * uB.rgb * pat.a + vec3(pow(rim, 10.0));
        float a = pow(2.0, -5.5 * sqrt(sat(uC.z * uB.r * pat.a)));
        float luma = max(dot(vec3(0.2126, 0.7152, 0.0722), uA.rgb), 1e-6);
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        color = clamp(uA.rgb / luma, 0.0, 1.0) * glassSpec(N, V, L1, L2, C1, C2, F0, a, ambient) + uD.rgb * uD.w * (Ld + vec3(X));
    } else if (uKind == 13) { // F0F45D78 Hydrodisplacer liquid (see the uKind 13 comment)
        float rim = sat(4.0 * om * om);
        vec2 g = -vTintWorldPos.xz;
        vec2 f1 = uHasN ? texture2D(uTexN, vec2(0.4 * g.x, 0.46666667 * g.y)).rg : vec2(0.5);
        vec2 f2 = uHasN ? texture2D(uTexN, g / 3.0).rg : vec2(0.5);
        vec2 xy = 2.0 * uA.w * (f1 - f2);
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
        N = normalize(T * scale * abs(xy.x) - B * scale * abs(xy.y) + N * (1.0 - dot(xy, xy)));
        vec3 F0 = vec3(1.0 + pow(rim, 10.0));
        float a = pow(2.0, -5.5 * sqrt(sat(uB.w)));
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        color = uA.rgb * Ld + uB.rgb * glassSpec(N, V, L1, L2, C1, C2, F0, a, ambient);
        alpha = 1.0;
    } else if (uKind == 15) { // 7EB73491 hydro harvester tank glass (see the uKind 15 comment)
        float rim = sat(4.0 * pow(om, uC.y));
        vec2 g = -vTintWorldPos.xz;
        vec2 fp = uHasN ? texture2D(uTexN, vec2(0.1 * g.x, 0.11666667 * g.y)).rg : vec2(0.5);
        vec2 fq = uHasN ? texture2D(uTexN, g / 12.0).rg : vec2(0.5);
        vec2 xy = 2.0 * (fp - fq);
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
        N = normalize(T * scale * abs(xy.x) - B * scale * abs(xy.y) + N * (1.0 - dot(xy, xy)));
        float a0 = sat(uA.w + rim);
        float s5 = uHasP ? texture2D(uTexP, vUV).r : 0.0;
        float s6 = uHasP ? texture2D(uTexP, 1.5 * vUV).r : 0.0;
        alpha = sat(uD.x * sat(1.0 - (1.0 - a0) * (1.0 - s5) * (1.0 - s6)));
        float luma = max(dot(vec3(0.2126, 0.7152, 0.0722), uA.rgb), 1e-6);
        vec3 F0 = clamp(uA.rgb / luma, 0.0, 1.0) * (uC.x + pow(rim, 10.0));
        float a = pow(2.0, -5.5 * sqrt(sat(uB.w)));
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        color = uB.rgb * Ld + glassSpec(N, V, L1, L2, C1, C2, F0, a, ambient);
    } else if (uKind == 17) { // 4E9B2CB3 taxi glass (see the uKind 17 comment)
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        float det = du1.x * du2.y - du1.y * du2.x;
        float idet = abs(det) > 1e-20 ? 1.0 / det : 0.0;
        vec3 Pu = (dp1 * du2.y - dp2 * du1.y) * idet, Pv = (dp2 * du1.x - dp1 * du2.x) * idet;
        Pu *= inversesqrt(max(dot(Pu, Pu), 1e-20)); Pv *= inversesqrt(max(dot(Pv, Pv), 1e-20));
        float face = gl_FrontFacing ? 1.0 : -1.0;
        float fade = sat(abs(vPos.z) * uB.y + uB.z);
        vec2 off = uB.x * face * (1.0 - fade) * vec2(-dot(V, Pu), -dot(V, Pv));
        float hA = uHasP ? texture2D(uTexP, vUV).r : 0.0;
        float hB = uHasP ? texture2D(uTexP, vUV + off).r : 0.0;
        float inner = sat(uA.w * (hA + hB));
        if (inner < uB.w) discard;   // attribute0.z = 4/255
        alpha = sat(uD.x * inner);
        // Shaded normal N' (API 9, linear z), the program's frame: T = -dP/du, B = sign normalize(n x T) on the +dP/dv side.
        vec3 n = normalize(vNrm), T = -Pu, B = cross(n, T);
        B *= (dot(B, Pv) < 0.0 ? -1.0 : 1.0) * inversesqrt(max(dot(B, B), 1e-20));
        vec2 xy = uHasN ? 2.0 * uD.w * (1.0 - fade) * (texture2D(uTexN, vUV).rg - 0.5) : vec2(0.0);
        vec3 Ns = face * normalize(T * xy.x + B * xy.y + n * (1.0 - dot(xy, xy)));
        vec3 c5 = uHasWindowC ? texture2D(uTexWindowC, vUV).rgb : vec3(0.0);   // window _c (API 5)
        if (uSrgbWindowC) c5 = linear(c5);
        vec2 g8 = uHasWindowMask ? texture2D(uTexWindowMask, vUV).rg : vec2(0.0);   // window _g (API 8) on the mask unit
        if (uSrgbWindowMask) g8 = linear(vec3(g8, 0.0)).rg;
        float a = pow(2.0, -5.5 * sqrt(sat(uD.y * g8.r)));
        vec3 F0 = vec3(uD.z * g8.g);
        vec3 ambient = ambientLight(Ns);
        vec3 Ld = (max(dot(Ns, L1), 0.0) * C1 + max(dot(Ns, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 body = mix(uA.rgb, uC.rgb, hA) * c5 + uC.w * windowEnvironment(reflect(-V, Ns), a);
        color = Ld * body + glassSpec(Ns, V, L1, L2, C1, C2, F0, a, ambient);
    } else if (uKind == 26) { // Rift Apart gbl_arch_glass (see the uKind 26 comment)
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        float det = du1.x * du2.y - du1.y * du2.x;
        float idet = abs(det) > 1e-20 ? 1.0 / det : 0.0;
        vec3 Pu = (dp1 * du2.y - dp2 * du1.y) * idet, Pv = (dp2 * du1.x - dp1 * du2.x) * idet;
        vec3 n0 = normalize(vNrm);
        vec3 T = Pu - n0 * dot(n0, Pu);
        T *= inversesqrt(max(dot(T, T), 1e-20));
        vec3 B = cross(n0, T);
        B *= dot(B, Pv) < 0.0 ? -1.0 : 1.0;
        vec2 xy = uHasN ? texture2D(uTexN, vUV).rg * 2.0 - 1.0 : vec2(0.0);
        vec3 Ns = normalize(N * (1.0 - dot(xy, xy)) + T * xy.x + B * xy.y);
        float s1 = 1.0 - sat(dot(Ns, V)), s2 = s1 * s1, rw = 0.5 * uA.w;
        float rim = sat((s2 * s2 - rw) / max(rw, 1e-6));
        float m5 = uHasP ? texture2D(uTexP, vUV).r : 0.0;
        if (uHasP && uSrgbP) m5 = screenLinear(m5);
        float pre = max(rim, uB.w) + m5;
        alpha = sat(pre);
        vec3 c6 = uHasWindowC ? texture2D(uTexWindowC, vUV).rgb : vec3(0.0);
        if (uHasWindowC && uSrgbWindowC) c6 = vec3(screenLinear(c6.r), screenLinear(c6.g), screenLinear(c6.b));
        vec4 g8 = uHasWindowMask ? texture2D(uTexWindowMask, vUV) : vec4(1.0);
        if (uHasWindowMask && uSrgbWindowMask) g8.rgb = vec3(screenLinear(g8.r), screenLinear(g8.g), screenLinear(g8.b));
        bool full = uB.y >= 0.5;
        vec3 F0 = full ? g8.rgb : vec3(g8.g);
        float gl = sat((full ? g8.a : sqrt(g8.r)) * uA.z);
        float E = uB.z * (1.0 - 0.5 * rim);
        if (uA.y != 0.0) E *= 4.0 * uC.x;
        vec3 ambient = ambientLight(Ns);
        vec3 Ld = (max(dot(Ns, L1), 0.0) * C1 + max(dot(Ns, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        float u = 0.9725 - 0.7514 * gl, a = u * u * u * u;
        color = c6 * (1.0 + alpha * (uB.x - 1.0)) * (E + Ld) + glassSpec(Ns, V, L1, L2, C1, C2, F0, a, ambient);
    } else if (uKind == 16) { // 4C184DCC Warmonger sight screen (see the uKind 16 comment)
        float t = uB.w;
        float th = -0.25 * t + 0.41176471 * cos(3.0 * t);
        vec2 r = vUV - 0.5;
        vec2 ringUV = 0.5 + vec2(cos(th) * r.x - sin(th) * r.y, sin(th) * r.x + cos(th) * r.y);
        vec4 s5 = uHasP ? texture2D(uTexP, vUV) : vec4(0.0);
        float s6 = uHasP ? texture2D(uTexP, ringUV).g : 0.0;
        float f = floor(-8.0 * fract(uB.z * t));
        float s7 = uHasN ? texture2D(uTexN, vec2(0.625 * (vUV.x - f) - 0.465, 5.0 * (vUV.y - f))).r : 0.0;
        float s8 = uHasN ? texture2D(uTexN, vec2(0.125 * vUV.x, vUV.y + 0.285 * t)).b : 0.0;
        float s9 = uHasN ? texture2D(uTexN, vec2(0.125 * vUV.x, vUV.y + 0.508 * t)).b : 0.0;
        float s10 = uHasN ? texture2D(uTexN, vec2(0.125 * vUV.x, vUV.y)).g : 0.0;
        float fres = sat(4.0 * pow(om, uA.w));
        float art = 1.0 - (1.0 - s5.b * s6) * (1.0 - s5.r);
        float E = sat(0.874 + fres) * (1.0 - 0.64359987 * (1.0 - s7 * s5.a) * (1.0 - art))
                * (1.0 - (1.0 - s10) * (1.0 - s8) * (1.0 - s9));
        if (sat(E) < uC.x) discard;   // attribute0.z, the material alpha cut-off
        alpha = sat(uC.y * sat(E));
        float F = uB.x + pow(fres, 10.0);
        vec3 F0 = vec3(F), F90 = vec3(sat(60.0 * F));
        float a = pow(2.0, -5.5 * sqrt(sat(uB.y)));
        vec3 k = clamp(uA.rgb / max(dot(vec3(0.2126, 0.7152, 0.0722), uA.rgb), 1e-6), 0.0, 1.0);
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 spec = k * (ggxGlass(N, V, L1, F0, F90, a) * C1 + ggxGlass(N, V, L2, F0, F90, a) * C2 + envSpecular(N, V, F0, F90, a, ambient));
        color = vec3(1.0, 0.47353148, 0.0) * (Ld + E) + spec;
    } else if (uKind == 18) { // 19D0F1FA turret energy shield (see the uKind 18 comment)
        float t = uA.w, u = vUV.x, v = vUV.y;
        float n3 = uHasWindowMask ? texture2D(uTexWindowMask, vec2(u - 0.035 * t, 1.5 * v + 0.05 * t)).r : 0.0;
        float n2 = uHasWindowN1 ? texture2D(uTexWindowN1, vec2(0.5 + 0.5 * u - 0.03 * t, 0.5 + 0.5 * v - 0.05 * t)).r : 0.0;
        float hx = uHasWindowN2 ? texture2D(uTexWindowN2, vec2(10.0 * u, 10.0 * v)).r : 1.0;
        vec3 sc = uHasWindowC ? texture2D(uTexWindowC, vUV).rgb : vec3(0.0);
        float R = sat(pow(length(vec2(u, v - 0.475)), 1.25));
        float f1 = fract(3.0 * (R - 0.2 * t));
        float q1 = min(1.0, f1 * f1) - 0.5;
        float f2 = fract(3.0 * (sat(R + sat(0.3 * abs(1.0 - n3 - n2))) - 0.2 * t));
        float q2 = min(1.0, f2 * f2) - 0.5;
        float ring = sat(0.5 * sat(1.0 - 0.5 * sqrt(q1 * q1 + 3.0 * q2 * q2)));
        float hexLine = sat(sat(1.0 - 20.0 * abs(hx)) / 3.0);
        float s = (ring + hexLine) * sqrt(abs(1.0 - u)) + sc.r + sc.b + sat(4.0 * sc.g - 3.0);
        float ks = uA.x * s, cover = sat(max(0.0, ks));
        if (cover < uB.x) discard;   // attribute0.z
        alpha = sat(uB.y * cover);   // attribute0.w
        color = uA.z * uB.z * ks * (20.0 * uA.y + 5.0) * vec3(36.0, 6.2873064, 0.30845268);
    } else if (uKind == 19) { // 678C5C0E turret targeting display, unlit branch (see the uKind 19 comment)
        float t = uA.z, u = vUV.x, v = vUV.y;
        float h1 = uHasWindowMask ? texture2D(uTexWindowMask, vec2(15.2 * u - 0.1, 15.2 * v - 0.1)).r : 1.0;
        float h2 = uHasWindowMask ? texture2D(uTexWindowMask, vec2(15.0 * u, 15.0 * v)).r : 1.0;
        vec3 th = uHasWindowN1 ? texture2D(uTexWindowN1, vUV).rgb : vec3(0.0);
        float nz = uHasWindowN2 ? texture2D(uTexWindowN2, vec2(0.01 * u - 0.1 * t, v + 0.1 * t)).r : 0.0;
        float d = length(vUV - 0.5);
        float ring = sat(pow(fract(t + d), 0.1));
        float hexA = sat(1.0 - 2.2222222 * abs(h1)), hexB = sat(1.0 - 20.0 * abs(h2));
        float hxx = (2.857143 * hexB + 0.6666667 * hexA) * (0.05 + d);
        float g = 1.5 * th.g + 5.0 * th.b * (1.0 - ring);
        float cover = sat(max(0.05 * hxx, (g + 1.5 * th.r) * (0.7 + 0.3 * nz)));
        if (cover < uB.x) discard;   // attribute0.z
        alpha = sat(uB.y * cover);   // attribute0.w
        float G = 0.25 + 0.75 * sat(g + 0.05 * hxx);
        float G50 = pow(G, 50.0), G100 = pow(G, 100.0), G200 = G100 * G100;
        vec3 c = vec3(pow(G, 0.1), uA.x * (G50 - G) + G, uA.x * (G200 - G100) + G100);
        color = 3.0 * uA.y * (5.0 * (0.9 + 0.2 * sin(PI * t)) + 1.0) * c;
    } else if (uKind == 14) { // jn_glass_parallax_mask 8DF14766 Novalis window glass PREVIEW (see the uKind 14 comment)
        vec3 n = normalize(vNrm);
        float face = gl_FrontFacing ? 1.0 : -1.0, nv = dot(n, V);
        float rim = sat(4.0 * pow(om, uB.y));
        vec2 uv11 = vUV;
        vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
#ifdef GL_ARB_shader_texture_lod
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos);
        vec3 t = cross(dp2, n) * du1.x + cross(n, dp1) * du2.x, b = cross(dp2, n) * du1.y + cross(n, dp1) * du2.y;
        if (uHasN && nv != 0.0 && dot(t, t) > 0.0 && dot(b, b) > 0.0) {   // interior parallax: T10.a march, secant height h*
            vec3 T = normalize(t), B = cross(n, T);   // the program's frame: B = h normalize(n x T), h the bitangent side
            B *= dot(B, b) > 0.0 ? -inversesqrt(max(dot(B, B), 1e-20)) : inversesqrt(max(dot(B, B), 1e-20));
            vec2 D = uB.x * face * vec2(dot(V, T), -dot(V, B)) / nv;
            int count = int(64.0 - 48.0 * sat(nv));
            float inv = 1.0 / float(count), depth = 1.0, oldHeight = 1.0, upper = 0.0, lower = 0.0, hu = 0.0, hl = 0.0;
            vec2 p = vUV;
            for (int i = 0; i < count; i++) {
                p -= D * inv; float h = texture2DGradARB(uTexN, p, du1, du2).a;
                float nextDepth = depth - inv;
                if (h > nextDepth) { upper = depth; lower = nextDepth; hu = oldHeight; hl = h; break; }
                oldHeight = h; depth = nextDepth;
            }
            float dPrev = upper - hu, dHit = lower - hl;
            float hs = dPrev != dHit ? (dPrev * lower - dHit * upper) / (dPrev - dHit) : 0.0;
            uv11 = vUV - (1.0 - hs) * D;
        }
#endif
        vec3 interior = uHasN ? texture2D(uTexN, uv11).rgb : vec3(0.0);
        if (uC.y > 0.5) interior = linear(interior);
        // UV1 images: mask (API 5) and the detail normal (API 8); without the second UV pair both are absent.
        float mask = uHasUV1 && uHasWindowMask ? texture2D(uTexWindowMask, vUV1).r : 0.0;
        if (uSrgbWindowMask) mask = linear(vec3(mask)).r;
        // World projection of APIs 6, 7, 9 (scale 0.075, dominant axis of the geometric normal: y, then x, then z; s its sign).
        vec3 wn = normalize(vTintWorldNrm), aw = abs(wn), W = vTintWorldPos;
        int axis = aw.y >= aw.x && aw.y >= aw.z ? 1 : (aw.x >= aw.z ? 0 : 2);
        float s = axis == 0 ? sign(wn.x) : (axis == 1 ? sign(wn.y) : sign(wn.z));
        vec2 wuv = 0.075 * (axis == 0 ? vec2(-s * W.z, -W.y) : (axis == 1 ? vec2(W.x, s * W.z) : vec2(s * W.x, -W.y)));
        vec3 g7 = uHasP ? texture2D(uTexP, wuv).rgb : vec3(0.0);
        if (uSrgbP) g7 = linear(g7);
        vec3 c9 = uHasWindowC ? texture2D(uTexWindowC, wuv).rgb : vec3(0.0);
        if (uSrgbWindowC) c9 = linear(c9);
        // Shaded normal N' (see the uKind 14 comment), in the native world frame, then to view space.
        vec3 Ns = N;
        vec3 dw1 = dFdx(W), dw2 = dFdy(W);
        vec3 tw = cross(dw2, wn) * du1.x + cross(wn, dw1) * du2.x, bw = cross(dw2, wn) * du1.y + cross(wn, dw1) * du2.y;
        if (dot(tw, tw) > 0.0 && dot(bw, bw) > 0.0) {
            vec3 Tw = normalize(tw), Bw = cross(wn, Tw);   // B = h normalize(n x T) as in the program, h from -bw's side
            Bw *= dot(Bw, bw) > 0.0 ? -inversesqrt(max(dot(Bw, Bw), 1e-20)) : inversesqrt(max(dot(Bw, Bw), 1e-20));
            vec2 e = (uHasWindowN1 ? texture2D(uTexWindowN1, wuv).rg : vec2(0.5)) - 0.5;
            float c = 1.0 - dot(e, e), sg = face * s;
            vec3 w1 = normalize(axis == 0 ? vec3(sg * c, e.y, -sg * e.x) : (axis == 1 ? vec3(e.x, sg * c, -sg * e.y) : vec3(e.x, e.y, sg * c)));
            float tt = dot(Tw, w1), bb = dot(Bw, w1), nn = dot(wn, w1), r2 = tt * tt + bb * bb;
            vec2 u1 = (sqrt(r2 + 0.25 * nn * nn) - 0.5 * nn) / max(r2, 1.0 / 256.0) * vec2(tt, bb);
            float z1 = 1.0 - dot(u1, u1);
            float s2 = 2.0 * uWindowP.x * (1.0 - sat(-vPos.z * uWindowP.z + uWindowP.y));   // distance fade of the detail map
            vec2 m2 = uHasUV1 && uHasWindowN2 ? s2 * (texture2D(uTexWindowN2, vUV1).rg - 0.5) : vec2(0.0);
            float z2 = 1.0 - dot(m2, m2);
            vec3 Nn = Tw * (0.5 * z2 * u1.x + z1 * m2.x) + Bw * (0.5 * z2 * u1.y + z1 * m2.y) + wn * (z1 * z2);
            if (dot(Nn, Nn) > 0.0) Ns = normalize(vNativeToView * Nn);
        }
        float a = pow(2.0, -5.5 * sqrt(sat(0.5 + uA.w * g7.r - 2.0 * mask)));
        float F = uB.z * g7.g + pow(rim, 10.0);
        vec3 k = clamp(uA.rgb / max(dot(vec3(0.2126, 0.7152, 0.0722), uA.rgb), 1e-6), 0.0, 1.0);
        vec3 F0 = vec3(F), F90 = vec3(sat(60.0 * F));
        vec3 Rs = reflect(-V, Ns);
        vec3 sky = windowEnvironment(Rs, a);                              // stands in for the cube-255 sample
        mat3 viewToNative = transpose(vNativeToView);
        vec3 ambient;   // A' from the probe volume where the lightgrid is bound, else the viewer ambient
        vec3 E = windowProbeVolume(vTintWorldPos, viewToNative * Ns, viewToNative * Rs, sky, ambientLight(Ns), ambient);   // E_c
        float sun = sceneShadow(vPos, N);   // T43.R: the viewer's sun cascades at this fragment (1 without scene effects)
        vec3 Ld = (sun * max(dot(Ns, L1), 0.0) * C1 + max(dot(Ns, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 spec = k * (sun * ggxGlass(Ns, V, L1, F0, F90, a) * C1 + ggxGlass(Ns, V, L2, F0, F90, a) * C2 + E * F);   // ao = Wocc = 1, r = 0
        vec3 Q = uE.rgb * mask + uB.w * interior + uD.w * uD.rgb * pow(0.5 + mask, 5.0) * c9 * (1.0 + uE.w * sky);
        color = (uC.x * interior.b + Ld) * Q + spec;
        alpha = 1.0;
    } else if (uKind == 9) { // character_glass_02 4DF1D438
        if (uHasN) {
            vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
            vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
            vec3 T = normalize(p2 * du1.x + p1 * du2.x), B = normalize(-(p2 * du1.y + p1 * du2.y));
            vec2 xy = texture2D(uTexN, vUV * vec2(uE.z, uE.w)).rg * 2.0 - 1.0;
            N = normalize(T * xy.x + B * xy.y + N * sqrt(max(1.0 - dot(xy, xy), 0.0)));
            ndv = sat(dot(N, V)); om = max(1.0 - ndv, 1e-6);
        }
        alpha = sat(uC.z + sat(4.0 * pow(om, uC.w)));
        vec3 ambient = ambientLight(N);
        vec3 X = uA.rgb * (1.0 + uC.x * pow(1.001 - ndv, uC.y) * ambient * sat(4.0 * sqrt(om)));   // E = viewer sky
        vec3 Q = clamp(uE.x * (uD.rgb + X) * pow(max(1.001 - ndv, 1e-6), uD.w) + X, 0.0, uE.y);
        float luma = max(dot(vec3(0.2126, 0.7152, 0.0722), uB.rgb), 1e-6);
        vec3 F0 = clamp(uB.w * clamp(uB.rgb / luma, 0.0, 1.0), 0.0, 1.0);
        float a = pow(2.0, -5.5 * sqrt(sat(uA.w)));
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        color = Q * Ld + glassSpec(N, V, L1, L2, C1, C2, F0, a, ambient);
    } else if (uKind == 3) { // 8716DC7A, time=0; cutoff=0, vertex alpha=fog fade=1
        vec2 uv = floor(vUV * uC.z) / uC.z;
        float h = uHasN ? texture2D(uTexN, uv).r : 0.0;
        if (uScreenSrgbN) h = screenLinear(h);
        float base = texture2D(uScreenNoiseA, vUV).a;
        alpha = sat(uC.x * base * (1.0 - h) + uC.y * h);
        vec3 tint = mix(uB.rgb, uA.rgb, h);
        float na = uHasP ? texture2D(uTexP, vUV).b : 0.0, nb = texture2D(uScreenNoiseB, vUV).b;
        if (uSrgbP) na = screenLinear(na);
        if (uScreenSrgbB) nb = screenLinear(nb);
        color = (1.0 + mix(uB.w, uA.w, h)) * (1.0 - (1.0-na)*(1.0-nb)*(1.0-tint));
    } else if (uKind == 12) { // 86DDE345 Victor von Ion tubes forward colour (see the uKind 12 comment)
        float t5 = uHasP ? texture2D(uTexP, vec2(1.0 - 2.0 * vUV.y + uB.y, 0.25 * vUV.x + uB.z - uB.y)).g : 0.0;   // API5 .G
        float t6 = uHasP ? texture2D(uTexP, vec2(2.0 * vUV.x + sat(0.3 - 0.6 * uB.z), 0.5 * vUV.y + uB.z - uB.y)).r : 0.0;    // API6 .R
        if (uSrgbP) { t5 = screenLinear(t5); t6 = screenLinear(t6); }
        float m = sat((t5 + t6 - uB.z) / max(0.00001, 1.0 - uB.z));
        float F = max(ndv - 0.00100004673, 0.0), F2 = F * F;
        color = 2.0 * uB.x * (1.0 + m) * (uC.rgb + uD.rgb * (F2 * F2 * F) + m * uA.w * uA.rgb);
        alpha = 1.0;
    } else if (uKind == 7) { // prisoner number forward colour (8CEC816B / 37C85F4C), time 0, fog fade and vertex alpha 1
        // uA = distort, b scale, vignette w, alpha-channel flag; uB.w = amplitude (CB0[115], presentation value); uC = Kc; uD = Ko.
        float b5 = uHasP ? texture2D(uTexP, vUV).b : 0.0;                                   // API5 at (u, v)
        float b6 = uHasN ? texture2D(uTexN, vec2(vUV.x, 2.0 * vUV.y)).b : 0.0;              // API6 at (u, 2v)
        float b7 = texture2D(uScreenNoiseB, vec2(vUV.x, 10.0 * vUV.y)).b;                   // API7 at (u, 10v)
        if (uSrgbP) b5 = screenLinear(b5);
        if (uScreenSrgbN) b6 = screenLinear(b6);
        if (uScreenSrgbB) b7 = screenLinear(b7);
        vec4 s8 = texture2D(uScreenNoiseA, vUV + uA.x * (b5 + b6));                          // API8, distorted
        if (uScreenSrgbA) s8.rgb = vec3(screenLinear(s8.r), screenLinear(s8.g), screenLinear(s8.b));
        float tt = (1.0 - uA.y * b7) * s8.r * (uA.w > 0.5 ? s8.a : s8.g);
        float gv = sat((1.0 - length(vec2(vUV.x - 0.5, 2.0 * vUV.y - 1.0)) - uA.z) / (1.0 - uA.z));
        color = 3.5 * uB.w * tt * (2.0 * uC.rgb * gv + uD.rgb);
        alpha = 1.0;
    } else if (uKind == 5) { // 93695188 forward colour; sin frozen at 0; cutoff 0, alpha 1, fog_fade 1
        float t = pow(abs(1.00100004673 - ndv), 0.2 * (1.0 - uB.w));
        float x = (1.0 - uC.x * (length(vPos) - uC.y)) * uC.z * uA.w * (1.0 - t);
        alpha = sat(x);
        color = uC.w * 7.0 * (uB.rgb + (uA.rgb - uB.rgb) * x * x);
    } else if (uKind == 4 && uE.z > 0.5) {   // F4D47ECE decoded closure (see the comment above GLASS_FRAGMENT)
        vec2 w = vTintWorldPos.xz;
        float t = uC.w, d = length(vPos);
        float h5 = texture2D(uWaterHeightA, vec2(0.105 * w.x + 0.252 * t, 0.095 * w.y - 0.246 * t)).r;
        float h6 = texture2D(uWaterHeightB, vec2(0.248 + 0.095 * w.x - 0.247 * t, 0.613 + 0.105 * w.y + 0.255 * t)).r;
        float hh = h5 + h6 - 1.0;
        vec2 a7 = vec2(0.133 + 0.315 * w.x + 0.2042 * t, 0.346 + 0.285 * w.y + 0.196 * t) + uC.x * hh;
        vec2 a8 = vec2(0.285 * w.x - 0.197 * t, 0.315 * w.y - 0.2013 * t) + uC.x * hh;
        vec2 b8 = vec2(0.0475 * w.x + 0.052 * t, 0.0525 * w.y + 0.048 * t) + uC.y * hh;
        vec2 b7 = vec2(0.133 + 0.0525 * w.x - 0.049 * t, 0.346 + 0.0475 * w.y - 0.051 * t) + uC.y * hh;
        float c1 = texture2D(uWaterHeightA, vec2(0.116 + 0.002625 * w.x + 0.0099 * t, 0.002375 * w.y + 0.011 * t)).r;
        float c2 = texture2D(uWaterHeightB, vec2(0.346 + 0.002375 * w.x - 0.012 * t, 0.133 + 0.002625 * w.y - 0.008 * t)).r;
        float crest = sat(uC.z * (1.0 - c1) * (1.0 - c2));
        float fd = sat(d / uD.w);
        float q1 = sat(crest * mix(uD.x, uD.x * uD.z, fd)), q2 = sat(crest * mix(uD.y, uD.y * uD.z, fd));
        // Tangent frame: native world X (the mesh tangent is not drawn), B = N x T as the program's sign(w) cross product.
        vec3 T = vec3(1.0, 0.0, 0.0) * uViewToWorld;
        T = normalize(T - N * dot(N, T)); vec3 Bt = cross(N, T);
        vec3 pa = waterNormal(N, T, Bt, q1, texture2D(uTexN, a7).rg) + waterNormal(N, T, Bt, q1, texture2D(uTexP, a8).rg);
        vec3 pb = waterNormal(N, T, Bt, q2, texture2D(uTexN, b7).rg) + waterNormal(N, T, Bt, q2, texture2D(uTexP, b8).rg);
        vec3 Nw = normalize(normalize(pa) + normalize(pb));
        // Water thickness along the view ray from the scene depth; none bound: no shore fade and no foam.
        float thick = 1.0e6;
        if (uHasSceneDepth) {
            float zn = texture2D(uSceneDepth, gl_FragCoord.xy / uSceneDepthInfo.xy).r * 2.0 - 1.0;
            float n = uSceneDepthInfo.z, f = uSceneDepthInfo.w;
            thick = 2.0 * n * f / (f + n - zn * (f - n)) + vPos.z;
        }
        float Zf = sat(uW[0].x * thick);
        float Fg = sat(pow(1.001 - ndv, uW[0].y));
        float cover = sat(sat((d - uW[0].z) / (uW[0].w - uW[0].z)) * (Zf - Fg * Zf));
        if (cover < 0.015686275) discard;   // attribute0.z = 4/255
        alpha = sat(uA.w * cover);
        vec3 env = uW[1].x * waterEnvironment(reflect(-V, Nw));
        vec3 pre = (1.0 - crest) * uB.w * mix(uA.rgb, uB.rgb, crest) + env * sat(1.0 - uW[1].y)
                 + sat(uW[1].y) * dot(vec3(0.3, 0.59, 0.11), env);
        color = clamp(pre, 0.0, 1.0) * (1.0 + sat(d / uW[1].w) * (uW[1].z - 1.0));
        if (uHasWaterFoam && thick < 1.0e5) {
            float g = uW[3].x * (texture2D(uWaterHeightA, a8).r + texture2D(uWaterHeightB, a7).r)
                    + uW[3].y * (texture2D(uWaterHeightA, b8).r + texture2D(uWaterHeightB, b7).r);
            vec2 fa = vec2(0.116 + 0.05 * uW[3].z * w.x + uW[4].x * hh + uW[5].x * t, 0.05 * uW[3].w * w.y + uW[4].x * hh + uW[5].y * t);
            vec2 fb = vec2(0.346 + 0.05 * uW[3].w * w.x + uW[4].y * hh + uW[5].z * t, 0.133 + 0.05 * uW[3].z * w.y + uW[4].y * hh + uW[5].w * t);
            float ra = texture2D(uWaterFoamA, fa).r, rb = texture2D(uWaterFoamB, fb).r;
            if (uWaterFoamSrgbA) ra = screenLinear(ra);
            if (uWaterFoamSrgbB) rb = screenLinear(rb);
            float m = sat(sat(ra * rb) * sat(pow(sat(g), uW[2].y)));
            color += sat(uW[2].x * m * (1.0 - sat(uW[2].z * pow(max(thick, 0.0), uW[2].w))));
        }
    } else if (uKind == 4) {
        vec2 xz = vTintWorldPos.xz;
        vec2 d = vec2(0.0);
        if (uE.y > 0.5) {
            // First source sample branch of F4D47ECE/59540726. Frozen engine time=0;
            // native world xz substitutes for unresolved CB0/attribute delta inputs.
            if (uHasWaterHeights) {
                float h5 = texture2D(uWaterHeightA, xz * vec2(0.105, 0.095)).r;
                float h6 = texture2D(uWaterHeightB, xz * vec2(0.095, 0.105) + vec2(0.248, 0.613)).r;
                float crossHeight = uE.x * (h5 + h6 - 1.0);
                if (uHasN) d += texture2D(uTexN, xz * vec2(0.315, 0.285) + vec2(0.133, 0.346) + crossHeight).rg * 2.0 - 1.0;
                if (uHasP) d += texture2D(uTexP, xz * vec2(0.285, 0.315) + crossHeight).rg * 2.0 - 1.0;
            } // Missing height inputs retain geometry normal; never invent sampled heights.
        } else {
            if (uHasN) d += texture2D(uTexN, xz * uC.xy + uC.zw).rg * 2.0 - 1.0;
            if (uHasP) d += texture2D(uTexP, xz * uD.xy + uD.zw).rg * 2.0 - 1.0;
        }
        d *= uB.y;
        // Tangent frame of the planar (x, z) mapping from screen derivatives, as for the patterned glass.
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(xz), du2 = dFdy(xz);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
        N = normalize(N + T * scale * d.x + B * scale * d.y);
        float a = pow(2.0, -5.5 * sqrt(sat(uB.z)));
        vec3 F0 = vec3(uB.x), F90 = vec3(1.0);
        float F = uB.x + (1.0 - uB.x) * pow(1.0 - sat(dot(N, V)), 5.0);
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 S = ggx(N, V, L1, F0, F90, a) * C1 + ggx(N, V, L2, F0, F90, a) * C2 + envSpecular(N, V, F0, F90, a, ambient);
        color = uA.rgb * Ld * (1.0 - F) + S;
        alpha = mix(uA.w, 1.0, F);
    } else if (uKind == 2) {
        float rim = sat(4.0 * pow(om, uB.z));
        alpha = sat(uB.y + rim);
        vec3 pick = uHasP ? texture2D(uTexP, vec2(uB.x, 0.5)).rgb : vec3(0.0);
        pick = uSrgbP ? linear(pick) : pick;
        vec3 F0 = vec3(greaterThan(pick, vec3(0.0))) * (uA.z + pow(rim, 10.0));   // sat(inf * pick) * (P2 + rim^10)
        vec3 F90 = vec3(greaterThan(F0, vec3(0.0)));
        if (uHasN) {   // Patterns_cma RG at uv * tiling: xy = sat(strength) * (2t - 1), z weight 1 - x^2 - y^2
            vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
            vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
            vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
            float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
            vec2 xy = sat(uA.y) * (texture2D(uTexN, vUV * uA.x).rg * 2.0 - 1.0);
            N = normalize(T * scale * xy.x - B * scale * xy.y + N * (1.0 - dot(xy, xy)));
        }
        vec3 ambient = ambientLight(N);
        float a = pow(2.0, -5.5 * sqrt(sat(uA.w)));
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 S = ggx(N, V, L1, F0, F90, a) * C1 + ggx(N, V, L2, F0, F90, a) * C2
               + envSpecular(N, V, F0, F90, a, ambient);
        color = S + 0.400295 * pick * Ld;
    } else if (uKind == 20) { // AE2B0B81 Telepathipus brain case (see the uKind 20 comment)
        vec3 n = normalize(vNrm);
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, n), p1 = cross(n, dp1);
        vec3 T = normalize(p2 * du1.x + p1 * du2.x), B = normalize(-(p2 * du1.y + p1 * du2.y));
        float t = uA.w, q = uE.y;
        vec2 fl = uHasWindowN2 ? texture2D(uTexWindowN2, vec2(0.3 * vUV.x - 0.1 * t, 0.3 * vUV.y + 0.025 * t)).rg : vec2(0.5);
        vec2 f = q * (2.0 * fl - 1.0);
        float zf = 1.0 - dot(f, f);
        vec3 g0 = uHasWindowMask ? texture2D(uTexWindowMask, vUV).rgb : vec3(0.0);
        if (uSrgbWindowMask) g0 = linear(g0);
        vec2 uv = vUV - 0.4 * g0.b * q * f.y * vec2(-dot(T, V), dot(B, V));
        vec2 m = uHasWindowN1 ? q * (2.0 * texture2D(uTexWindowN1, uv).rg - 1.0) : vec2(0.0);
        float zm = 1.0 - dot(m, m);
        vec3 G = uHasWindowMask ? texture2D(uTexWindowMask, uv).rgb : vec3(0.0);
        if (uSrgbWindowMask) G = linear(G);
        vec4 c4 = uHasWindowC ? texture2D(uTexWindowC, uv) : vec4(0.0);
        vec3 C = uSrgbWindowC ? linear(c4.rgb) : c4.rgb;
        float w = 3.0 * G.b * zm;
        vec3 Ns = normalize(T * (m.x * zf + w * f.x) + B * (m.y * zf + w * f.y) + n * (zm * zf));
        float e = abs(1.001 - sat(dot(normalize(T * m.x + B * m.y + n * zm), V)));
        float a = pow(2.0, -5.5 * sqrt(sat(G.r * mix(uD.x, uD.y, c4.a))));
        vec3 F0 = vec3(sat(G.g * mix(uD.z, uD.w, c4.a)));
        vec3 A = clamp(uC.w * mix(uC.rgb, uB.rgb, pow(e, uB.w)), 0.0, 1.0);
        float s = sat(pow(10.0 * pow(e, 4.0), 5.0));
        float k = 1.0;
        if (uHasSceneDepth) {
            float zn = texture2D(uSceneDepth, gl_FragCoord.xy / uSceneDepthInfo.xy).r * 2.0 - 1.0;
            float zN = uSceneDepthInfo.z, zF = uSceneDepthInfo.w;
            k = sat((abs(2.0 * zN * zF / (zF + zN - zn * (zF - zN)) + vPos.z) - 1.0) / 3.0);
        }
        vec3 rest = (1.0 - c4.a) * ((1.0 - s) * k * uA.rgb + s * vec3(0.83577013, 0.16456541, 0.41727373) * C) + c4.a * C;
        float wbg = (1.0 - k) * (1.0 - s) * (1.0 - c4.a);
        vec3 ambient = ambientLight(Ns);
        vec3 Ld = (max(dot(Ns, L1), 0.0) * C1 + max(dot(Ns, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 S = A * glassSpec(Ns, V, L1, L2, C1, C2, F0, a, ambient);
        if (uHasSceneColour) {
            vec3 bg = texture2D(uSceneColour, gl_FragCoord.xy / uSceneDepthInfo.xy).rgb;
            color = (rest + wbg * bg) * Ld + S;
            alpha = sat(uE.x);
        } else {
            alpha = sat(uE.x) * (1.0 - wbg);
            color = (rest * Ld + S) / max(1.0 - wbg, 1e-4);
        }
    } else if (uKind == 21) { // 39FDC0B9 Deplanetizer dome glass (see the uKind 21 comment)
        vec2 uvs = vUV * uB.z;
        vec3 dp1 = dFdx(vPos), dp2 = dFdy(vPos); vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        float det = du1.x * du2.y - du1.y * du2.x;
        float idet = abs(det) > 1e-20 ? 1.0 / det : 0.0;
        vec3 Pu = (dp1 * du2.y - dp2 * du1.y) * idet, Pv = (dp2 * du1.x - dp1 * du2.x) * idet;
        Pu *= inversesqrt(max(dot(Pu, Pu), 1e-20)); Pv *= inversesqrt(max(dot(Pv, Pv), 1e-20));
        float face = gl_FrontFacing ? 1.0 : -1.0;
        // Shaded normal N' (API 6, linear z) in the uKind 17 frame: T = -dP/du, B = sign normalize(n x T) on the +dP/dv side.
        vec3 n = normalize(vNrm), T = -Pu, B = cross(n, T);
        B *= (dot(B, Pv) < 0.0 ? -1.0 : 1.0) * inversesqrt(max(dot(B, B), 1e-20));
        vec2 xy = uHasN ? 2.0 * uB.w * (1.0 - uC.z) * (texture2D(uTexN, uvs).rg - 0.5) : vec2(0.0);
        vec3 Ns = face * normalize(T * xy.x + B * xy.y + n * (1.0 - dot(xy, xy)));
        float rim = pow(abs(1.001 - sat(dot(Ns, V))), 0.65);
        float a0 = sat(uA.w + rim);
        if (a0 < uC.y) discard;   // attribute0.z
        alpha = sat(a0 * uC.x);   // attribute0.w
        float E = pow(rim, 1.678);
        vec2 g8 = uHasWindowMask ? texture2D(uTexWindowMask, uvs).rg : vec2(0.0);   // _g (API 8) on the mask unit
        if (uSrgbWindowMask) g8 = linear(vec3(g8, 0.0)).rg;
        float a = pow(2.0, -5.5 * sqrt(sat(mix(uB.x, g8.r, E))));
        vec3 F0 = vec3(mix(uB.y, g8.g, E));
        color = uA.rgb * glassSpec(Ns, V, L1, L2, C1, C2, F0, a, ambientLight(Ns));
    } else if (uKind == 22) { // 05C96D48 Deplanetizer dwarf star, unlit (see the uKind 22 comment)
        float t = uA.y, u = vUV.x, v = vUV.y;
        float s0x = uHasWindowMask ? texture2D(uTexWindowMask, vec2(2.0 * u + 0.01 * t, v - 0.03 * t)).r : 0.0;
        vec2 s1 = uHasWindowN1 ? texture2D(uTexWindowN1, vec2(5.0 * u + 0.025 * t, 4.0 * v + 0.025 * t)).rg : vec2(0.0);
        if (uSrgbWindowMask) s0x = linear(vec3(s0x)).r;
        float s0z = 0.0;   // the program reads s0.z; the BC5 image has two channels, so the third reads 0
        float U = u + 0.04 * (s1.x + 0.2746773 * (s0x - s1.x));
        float Vs = v + 0.04 * (s1.y + 0.2746773 * (s0z - s1.y));
        float n2 = uHasWindowN2 ? texture2D(uTexWindowN2, vec2(7.0 * U - 0.14 + 0.03 * t, 4.5 * Vs - 0.09 - 0.002 * t)).r : 0.0;
        float n3 = uHasWindowC ? texture2D(uTexWindowC, vec2(8.0 * U - 0.16 + 0.02 * t, 5.0 * Vs - 0.1 + 0.005 * t)).r : 0.0;
        float n4 = uHasP ? texture2D(uTexP, vec2(4.0 * U - 0.08 + 0.015 * t, 3.0 * Vs - 0.06 + 0.005 * t)).r : 0.0;
        if (uSrgbWindowC) n3 = linear(vec3(n3)).r;
        if (uSrgbP) n4 = linear(vec3(n4)).r;
        float m = min(1.0, abs(min(1.0, abs(n3 - n2)) - (0.9 * n4 - 0.7)));
        float b = sat(0.95 - 0.25 * m);
        float d = sat(5.0 * (b - (1.0 - uC.x)) / max(1e-5, uC.x));
        if (d < 1.0 || d < uC.y) discard;   // dissolve (attribute2.x) and cut (attribute0.z)
        alpha = sat(uC.z * d);
        float k = uA.z;
        float g = (k == 0.0 ? 0.0 : sat(pow(abs(k), 0.4))) + 0.05 * sin(t * (5.0 * k + 3.0));
        float f = pow(1.001 - ndv, 3.0);
        float q = max(1.0 - m, 0.0);
        vec3 Nc = vec3(pow(q, 4.0 - 2.5 * g), pow(q, 20.0 - 15.0 * g), pow(q, 100.0 - 70.0 * g));
        vec3 Rm = vec3(0.4072402 * pow(f, 0.1), 0.06847817 * f * f * f, 0.0);
        color = 3.0 * uA.x * (3.0 * g + 4.0) * uB.w * uB.rgb * mix(Nc, mix(Rm, Nc, 0.16202937), f);
    } else if (uKind == 23) { // FDF7FDFB incandescent flat colour (see the uKind 23 comment)
        float a = pow(2.0, -5.5 * sqrt(sat(uB.y)));
        color = glassSpec(N, V, L1, L2, C1, C2, vec3(uB.x), a, ambientLight(N)) + uA.rgb * uA.w;
        alpha = sat(uB.z);
    } else if (uKind == 24) { // 83652CC4 mo_decal_gnormal mesh decal (see the uKind 24 comment)
        vec4 c = uHasWindowC ? texture2D(uTexWindowC, vUV) : vec4(0.0);
        if (uSrgbWindowC) c.rgb = linear(c.rgb);
        float cover = sat(c.a);
        if (cover < uC.x) discard;   // attribute0.z
        alpha = sat(cover * uB.w);   // attribute0.w
        vec2 g = uHasWindowMask ? texture2D(uTexWindowMask, vUV).rg : vec2(0.0);
        if (uSrgbWindowMask) g = linear(vec3(g, 0.0)).rg;
        vec3 A = mix(c.rgb, clamp(pow(abs(c.rgb * uB.rgb), vec3(uA.w)), 0.0, 1.0), uA.z);
        float a = pow(2.0, -5.5 * sqrt(sat(uA.y * g.r)));
        vec3 ambient = ambientLight(N);
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        color = A * Ld + glassSpec(N, V, L1, L2, C1, C2, vec3(uA.x * g.g), a, ambient);
    } else if (uKind == 25) { // DB658C65 test dummy energy ball, unlit (see the uKind 25 comment)
        float t = uA.y, r = uA.z, u = vUV.x, v = vUV.y;
        vec3 e3 = uHasWindowMask ? texture2D(uTexWindowMask, vec2(1.0 - 2.0 * v - r, u + r)).rgb : vec3(0.0);
        if (uSrgbWindowMask) e3 = linear(e3);
        float pick = floor(3.0 * r);
        float e = pick < 1.0 ? e3.r : (pick < 2.0 ? e3.g : e3.b);
        float n1 = uHasWindowN1 ? texture2D(uTexWindowN1, vec2(0.75 * u + 0.125, v - 0.25 * t)).r : 0.0;
        float n2 = uHasWindowN2 ? texture2D(uTexWindowN2, vec2(u, v - 0.5 * t + 0.474)).r : 0.0;
        float S = e + n1 + 0.219 * n2 + min(1.0, abs(1.001 - ndv));
        float s = sat(S);
        if (s < uB.y) discard;   // attribute0.z
        alpha = sat(uB.z * s);   // attribute0.w
        color = uA.x * uB.x * (1.0 + S) * vec3(0.8894421, 5.0, 4.523306);
    } else {
        alpha = sat(pow(1.001 - ndv, uC.x) * (uC.z + sat(uC.w + sat(4.0 * pow(om, uD.y)))));
        vec3 tint = clamp(uB.w * clamp(uB.rgb / max(dot(vec3(0.2126, 0.7152, 0.0722), uB.rgb), 1e-6), 0.0, 1.0), 0.0, 1.0);
        vec3 ambient = ambientLight(N);
        float a = pow(2.0, -5.5 * sqrt(sat(uA.w)));
        vec3 X = uA.rgb * (1.0 + uC.y * pow(1.001 - ndv, uD.x) * ambient * sat(4.0 * sqrt(om)));   // E = viewer sky
        vec3 Ld = (max(dot(N, L1), 0.0) * C1 + max(dot(N, L2), 0.0) * C2 + ambient) / PI * diffuseScale();
        vec3 R = glassSpec(N, V, L1, L2, C1, C2, tint, a, ambient);   // F0 = tint, F90 = sat(60 tint), as 4DF1D438
        color = R + X * Ld;
    }
    gl_FragColor = vec4(displayFog(color), alpha);
}
"""
# Scene geometry uses the same material evaluation/discard path as the displayed surface.
# The macro is emitted only for the level scene programs; model programs retain one output.
import re as _re
_SCENE_OUTPUT = """
vec3 sceneCaptureNormal;
#ifdef RC_SCENE_EFFECTS
uniform bool uSceneGeometry;
#endif
void sceneOutput(vec4 color){
#ifdef RC_SCENE_EFFECTS
 if(uSceneGeometry){gl_FragData[0]=vec4(normalize(sceneCaptureNormal)*0.5+0.5,1.0);gl_FragData[1]=vec4(max(-vPos.z,0.0));return;}
 gl_FragData[0]=color;
#else
 gl_FragColor=color;
#endif
}
"""
FOG = """
// Level atmosphere height fog (nwo.levels.fog): the game's analytic fog, per fragment. The ramps
// (a, b, alpha, beta) and the start distance are camera-relative per-frame values; uFogOn 0 is no fog.
// uViewToWorld turns the view-space position into a camera-relative offset in the Z-up presentation
// basis, whose Z is the game's native Y, the height the profile is a function of. Applied to the lit
// colour before exposure and tonemap, the same units as the sky dome.
uniform int uFogOn; uniform vec3 uFogColour;
uniform vec4 uFogA; uniform vec4 uFogB; uniform vec4 uFogAlpha; uniform vec4 uFogBeta;
uniform vec4 uFogMisc;   // horizontal-ray c88, c89, exponent, start distance
float fogTransmittance() {
    vec3 rel = uViewToWorld * vPos;
    float dist = length(rel);
    float dy = rel.z;
    float tau;
    if (abs(dy) < 0.05) {
        tau = uFogMisc.x * dist + uFogMisc.y;   // near-horizontal: constant density, avoids a 1/dy blow-up in float
    } else {
        float hs = uFogMisc.w * dy / dist;
        vec4 ramp_s = clamp(uFogA * hs + uFogB, 0.0, 1.0);
        vec4 ramp_e = clamp(uFogA * dy + uFogB, 0.0, 1.0);
        vec4 part = uFogAlpha * (ramp_e * ramp_e - ramp_s * ramp_s) + uFogBeta * (ramp_e - ramp_s);
        tau = dist / dy * (part.x + part.y + part.z + part.w);
    }
    if (tau > 0.0) tau = pow(tau, uFogMisc.z);
    return clamp(exp2(-tau), 0.0, 1.0);
}
vec3 displayFog(vec3 color) {
    if (uFogOn != 0) color = mix(uFogColour, color, fogTransmittance());
    return display(color);
}
"""
FRAGMENT=_re.sub(r'gl_FragColor\s*=\s*([^;]+);',r'sceneOutput(\1);',FRAGMENT)
FRAGMENT=FRAGMENT.replace('vec3 N = normalize(vNrm);','vec3 N = normalize(vNrm); sceneCaptureNormal=N;',1)
FRAGMENT = FRAGMENT.replace("// @lighting\n", LIGHTING+FOG+_SCENE_OUTPUT)
GLASS_FRAGMENT = GLASS_FRAGMENT.replace("// @lighting\n", LIGHTING+FOG)
GLASS_KINDS = {"character_glass": 1, "glass_patterned": 2, "screen": 3, "water": 4, "bright_glow": 5,
               "eye_cornea": 6, "number_display": 7, "glass_basic": 8, "glass_cg02": 9, "glass_jn": 10, "glass_thumper": 11,
               "ion_tubes": 12, "glass_liquid": 13, "window_glass": 14, "glass_tank": 15, "warmonger_reticle": 16, "glass_taxi": 17,
               "turret_shield": 18, "turret_hud": 19, "brain_case": 20, "glass_tinted_spec": 21, "dwarf_star": 22,
               "flat_incandescent": 23, "decal_gnormal": 24, "energy_ball": 25, "rcra_arch_glass": 26}


# Rift Apart gbl_arch_glass scales its emission by 4 m_AdaptedLuminance (GlobalWorldCB, offset 204) when a material sets the adapt flag. The
# game's per-frame value is not known; the preview uses the review adapted luminance of the translated programs
# (games.rcra.surface.REVIEW_ADAPTED_LUMINANCE, 0.18: the game's tone map exposes by 0.18 / L, the review render by 1). Not game data.
RCRA_ADAPTED_LUMINANCE = 0.18


def frame_fade(time, rate):
    """Presentation stand-in for the per-frame CB0[107]: a value in [0, 1) hashed from the game frame index floor(time * rate).

    The capture shows a new, uncorrelated value each frame; the engine's generator is unknown, so this is not its sequence."""
    n = int(time * rate) & 0xFFFFFFFF
    for _ in range(2):
        n = ((n ^ (n >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (n ^ (n >> 16)) / 4294967296.0


def record_colour_encode(colour):
    """The dwarf star's encode of its instance record colour (05C96D48): max(0, 1.055 c^(1/2.4) - 0.055) per channel, no linear segment."""
    return tuple(max(0.0, 1.055 * abs(float(c)) ** (1.0 / 2.4) - 0.055) for c in colour)


def glass_uniforms(forward, time=None):
    """(uKind, uA, uB, uC, uD) for a texture_preview 'forward' entry.

    ``time`` is the view's presentation clock for the time-driven kinds: it replaces the ion tubes', the Warmonger sight's,
    the energy ball's and the decoded water closure's static CB0[99], and for the ion tubes, the energy ball and the number displays the static CB0[107] by
    the per-frame ``frame_fade``; None keeps the static values."""
    p = forward["params"]
    if forward["kind"] == "screen":
        return (3, (*p["colour_a"], p["intensity_a"]), (*p["colour_b"], p["intensity_b"]),
                (p["alpha_base"], p["mask_strength"], p["grid"], 0.0), (0.0,) * 4)
    if forward["kind"] == "number_display":
        w = p["vignette_w"] if time is None else p["vignette_w"] + p["vignette_slope"] * frame_fade(time, p["fade_frame_rate"])
        return (GLASS_KINDS["number_display"], (p["distort"], p["b_scale"], w, 1.0 if p["alpha_channel"] else 0.0), (0.0, 0.0, 0.0, p["amplitude"]),
                (*p["kc"], 0.0), (*p["ko"], 0.0))
    if forward["kind"] == "ion_tubes":
        clock = (p["time"], p["fade"]) if time is None else (time, frame_fade(time, p["fade_frame_rate"]))
        return (GLASS_KINDS["ion_tubes"], (*p["colour"], p["gain"]), (p["amplitude"], *clock, 0.0),
                (*p["base"], 0.0), (*p["rim"], 0.0))
    if forward["kind"] == "bright_glow":
        return (5, (*p["colour"], p["gain"]), (*p["colour_lo"], p["sharp"]),
                (p["dist_k"], p["dist0"], p["weight"], p["amplitude"]), (0.0,) * 4)
    if forward["kind"] == "eye_cornea":
        return (6, (p["fade_start"], p["fade_end"], p["power_near"], p["power_far"]),
                (p["reflect_base"], p["reflect_weight"], p["highlight_normal"], p["env_normal"]),
                (p["highlight_k"], 0.0, 0.0, 0.0), (0.0,) * 4)
    if forward["kind"] == "water" and forward.get("surface"):
        s = forward["surface"]
        return (4, (*s["shallow_colour"], s["opacity"]), (*s["body"], s["crest_colour"]),
                (s["displacement_a"], s["displacement_b"], s["crest_scale"], s["time"] if time is None else time),
                (s["strength_a"], s["strength_b"], s["far_strength"], s["strength_distance"]),
                (s["displacement_a"], 1.0, 1.0, 0.0))
    if forward["kind"] == "water":
        sampling = forward.get("sampling") or {}
        return (4, (*p["body"], p["opacity"]), (p["f0"], p["normal_strength"], p["gloss"], 0.0),
                tuple(p["uv_a"]), tuple(p["uv_b"]),
                (float(sampling.get("displacement", 0.0)), 1.0 if sampling else 0.0, 0.0, 0.0))
    if forward["kind"] == "glass_basic":
        return (GLASS_KINDS["glass_basic"], (*p["tint"], p["rim_bias"]), (*p["body"], p["gloss"]), (p["f0_base"], p["rim_exp"], 0.0, 0.0), (p["alpha_scale"], 0.0, 0.0, 0.0), (0.0,) * 4)
    if forward["kind"] == "glass_jn":
        return (GLASS_KINDS["glass_jn"], (*p["tint"], p["rim_bias"]), (*p["colour"], p["weight"]), (p["f0_base"], p["rim_exp"], p["gloss"], 0.0),
                (p["alpha_scale"], 0.0, 0.0, 0.0), (0.0,) * 4)
    if forward["kind"] == "glass_thumper":
        return (GLASS_KINDS["glass_thumper"], (*p["tint"], p["rim_bias"]), (*p["body"], p["normal_strength"]),
                (p["tiling"], p["f0_base"], p["gloss"], p["rim_exp"]), (*p["glow_colour"], p["amplitude"]), (0.0,) * 4)
    if forward["kind"] == "glass_patterned_add":   # uKind 11 without the noise texture (X = 0) and glow
        return (GLASS_KINDS["glass_thumper"], (*p["tint"], p["rim_bias"]), (*p["body"], p["normal_strength"]),
                (p["tiling"], p["f0_base"], p["gloss"], p["rim_exp"]), (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "glass_liquid":
        return (GLASS_KINDS["glass_liquid"], (*p["body"], p["normal_strength"]), (*p["spec_tint"], p["gloss"]),
                (p["fill"], 0.0, 0.0, 0.0), (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "glass_tank":
        return (GLASS_KINDS["glass_tank"], (*p["tint"], p["rim_bias"]), (*p["body"], p["gloss"]),
                (p["f0_base"], p["rim_exp"], 0.0, 0.0), (p["alpha_scale"], 0.0, 0.0, 0.0), (0.0,) * 4)
    if forward["kind"] == "rcra_arch_glass":
        return (GLASS_KINDS["rcra_arch_glass"], (p["soft_flag"], p["emissive_adapt"], p["gloss_scale"], p["rim_width"]),
                (p["colour_k"], p["g_mode"], p["emission"], p["alpha_floor"]), (RCRA_ADAPTED_LUMINANCE, 0.0, 0.0, 0.0),
                (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "glass_taxi":
        return (GLASS_KINDS["glass_taxi"], (*p["tint"], p["height_weight"]),
                (p["parallax_depth"], p["fade_scale"], p["fade_bias"], p["alpha_test"]),
                (*p["tint_dense"], p["env_weight"]), (p["alpha_scale"], p["gloss_scale"], p["f0_scale"], p["normal_scale"]),
                (0.0,) * 4)
    if forward["kind"] == "turret_shield":
        return (GLASS_KINDS["turret_shield"], (p["gain"], p["emission"], p["amplitude"], p["time"] if time is None else time),
                (p["alpha_cut"], p["alpha_scale"], p["fog_transmittance"], 0.0), (0.0,) * 4, (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "brain_case":
        return (GLASS_KINDS["brain_case"], (*p["body"], p["time"] if time is None else time), (*p["tint_grazing"], p["tint_exp"]),
                (*p["tint_facing"], p["tint_scale"]), (p["gloss_open"], p["gloss_painted"], p["f0_open"], p["f0_painted"]),
                (p["alpha_scale"], p["normal_scale"], 0.0, 0.0))
    if forward["kind"] == "glass_tinted_spec":
        return (GLASS_KINDS["glass_tinted_spec"], (*p["tint"], p["rim_bias"]), (p["gloss"], p["f0_base"], p["uv_scale"], p["normal_scale"]),
                (p["alpha_scale"], p["alpha_test"], 0.0, 0.0), (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "dwarf_star":
        return (GLASS_KINDS["dwarf_star"], (p["amplitude"], p["time"] if time is None else time, p["k"], 0.0),
                (*record_colour_encode(p["record_colour"]), p["fog_transmittance"]), (p["dissolve"], p["alpha_cut"], p["alpha_scale"], 0.0),
                (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "energy_ball":
        clock = (p["time"], p["frame_random"]) if time is None else (time, frame_fade(time, p["frame_rate"]))
        return (GLASS_KINDS["energy_ball"], (p["amplitude"], *clock, 0.0), (p["fog_transmittance"], p["alpha_cut"], p["alpha_scale"], 0.0),
                (0.0,) * 4, (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "flat_incandescent":
        return (GLASS_KINDS["flat_incandescent"], (*p["colour"], p["emission_scale"]), (p["f0"], p["gloss"], p["alpha_scale"], 0.0),
                (0.0,) * 4, (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "decal_gnormal":
        return (GLASS_KINDS["decal_gnormal"], (p["f0"], p["gloss"], p["albedo_blend"], p["albedo_power"]),
                (*p["record_colour"], p["alpha_scale"]), (p["alpha_cut"], 0.0, 0.0, 0.0), (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "turret_hud":
        return (GLASS_KINDS["turret_hud"], (p["variant"], p["amplitude"], p["time"] if time is None else time, 0.0),
                (p["alpha_cut"], p["alpha_scale"], p["fog_transmittance"], 0.0), (0.0,) * 4, (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "warmonger_reticle":
        return (GLASS_KINDS["warmonger_reticle"], (*p["colour"], p["fresnel_exp"]),
                (p["f0_base"], p["gloss"], p["frame_rate"], p["time"] if time is None else time),
                (p["alpha_cut"], p["alpha_scale"], 0.0, 0.0), (0.0,) * 4, (0.0,) * 4)
    if forward["kind"] == "window_glass":
        return (GLASS_KINDS["window_glass"], (*p["tint"], p["gloss"]),
                (p["parallax_depth"], p["rim_exp"], p["f0_weight"], p["interior_weight"]),
                (p["interior_light"], 1.0 if p.get("interior_srgb") else 0.0, 0.0, 0.0),
                (*p["colour"], p["glass_weight"]), (*p["mask_tint"], p["sky_weight"]))
    if forward["kind"] == "glass_cg02":
        return (GLASS_KINDS["glass_cg02"], (*p["body"], p["gloss"]), (*p["tint"], p["tint_scale"]),
                (p["env_scale"], p["env_exp"], p["alpha_floor"], p["alpha_exp"]), (*p["rim_colour"], p["rim_exp"]),
                (p["rim_mult"], p["rim_cap"], p["normal_u"], p["normal_v"]))
    if forward["kind"] == "glass_patterned":
        return (2, (p["tiling"], p["normal_strength"], p["f0"], p["gloss"]),
                (p["pick_u"], p["rim_bias"], p["rim_exp"], 0.0), (0.0,) * 4, (0.0,) * 4)
    return (1, (*p["body"], p["gloss"]), (*p["tint"], p["tint_scale"]),
            (p["alpha_exp"], p["env_scale"], p["alpha_bias"], p["rim_bias"]), (p["env_exp"], p["rim_exp"], 0.0, 0.0))


# Texture units of the decoded water closure's extra samplers (the glass pass binds no other texture there).
WATER_FOAM_TEXTURE_UNITS = (7, 8)
SCENE_DEPTH_TEXTURE_UNIT = 9
SCENE_COLOUR_TEXTURE_UNIT = 14   # the frame's colour copy read by the Telepathipus brain case (uKind 20); free in the glass program
# The window glass rule's extra images (uKind 14), unused by every other glass kind:
# (unit, texture_preview role, sampler, has flag, sRGB flag or None). Normal maps are always Non-Color.
WINDOW_GLASS_TEXTURES = ((10, "_window_mask", "uTexWindowMask", "uHasWindowMask", "uSrgbWindowMask"),
                         (11, "_window_n1", "uTexWindowN1", "uHasWindowN1", None),
                         (12, "_window_n2", "uTexWindowN2", "uHasWindowN2", None),
                         (13, "_window_c", "uTexWindowC", "uHasWindowC", "uSrgbWindowC"))
WINDOW_GLASS_TEXTURE_UNITS = tuple(row[0] for row in WINDOW_GLASS_TEXTURES)
# The taxi glass (uKind 17) reads its window _g and _c on two of those units: the _g as uTexWindowMask, the _c as uTexWindowC.
TAXI_GLASS_TEXTURES = ((10, "_window_g", "uTexWindowMask", "uHasWindowMask", "uSrgbWindowMask"),
                       (13, "_window_c", "uTexWindowC", "uHasWindowC", "uSrgbWindowC"))


def window_glass_uniform(forward):
    """uWindowP of GLASS_FRAGMENT uKind 14: (CB0[95], instance record dwords 2, 3); zeros for every other forward kind."""
    if (forward or {}).get("kind") != "window_glass":
        return (0.0, 0.0, 0.0, 0.0)
    p = forward["params"]
    return (float(p["cb0_95"]), float(p["record_fade"][0]), float(p["record_fade"][1]), 0.0)


def water_surface_uniforms(forward):
    """The six uW vectors of the decoded water closure (zeros for every other forward kind); see GLASS_FRAGMENT."""
    s = (forward or {}).get("surface") if (forward or {}).get("kind") == "water" else None
    if not s:
        return [(0.0,) * 4] * 6
    return [(s["depth_fade"], s["grazing_power"], s["near_fade_start"], s["near_fade_end"]),
            (s["environment_scale"], s["environment_luminance"], s["far_reflection"], s["reflection_distance"]),
            (s["foam_scale"], s["foam_power"], s["thickness_scale"], s["thickness_power"]),
            (s["foam_height_a"], s["foam_height_b"], s["foam_scale_u"], s["foam_scale_v"]),
            (s["foam_displacement_a"], s["foam_displacement_b"], 0.0, 0.0),
            (s["foam_scroll_au"], s["foam_scroll_av"], s["foam_scroll_bu"], s["foam_scroll_bv"])]


OPAQUE_UNIFORMS = (
    "uPuddles", "uPuddleTex", "uHasPuddleAtlas", "uPuddle0", "uPuddle1", "uPuddle2", "uPuddle3", "uPuddleNoiseScale", "uPuddleRippleScale",
    "uRockBlend", "uCraterBlend", "uCraterP", "uMudBlend", "uMudP0", "uMudP1", "uMudP2", "uPuddleSludge", "uGrassBlend", "uGrassP", "uSedKind", "uSedA", "uSedB", "uSedPaint", "uSedScale", "uSedSrgb", "uCoralBlend", "uCoralA", "uCoralB", "uCoralNoise", "uCoralScroll", "uCoralPaint", "uCoralScale", "uCoralSrgb", "uRockTex", "uRockSrgb", "uRockScale0", "uRockScale1", "uRockTint", "uRockP", "uRockBreakup",
    "uSkin", "uBoneTex", "uBoneWidth", "uMode", "uColor", "uTexC", "uTexG", "uTexN", "uHasC", "uHasG", "uHasN",
    "uSrgbC", "uSrgbG", "uGMode", "uSpecScale", "uGlossScale", "uSelfLitG", "uK",
    "uTwoColorMetal", "uMetalDiffuseA", "uMetalDiffuseB", "uMetalSpecA", "uMetalSpecB", "uMetalP",
    "uParallax", "uParallaxNormal", "uHasParallaxHeight", "uTexParallaxHeight", "uParallaxP",
    "uFoliage", "uAlphaCut", "uAlphaOut", "uPaneOpacity", "uLeafColour", "uLeafP", "uLeafPalette", "uTexCma", "uHasCma", "uSrgbCma",
    "uFresnelTint", "uFresnelC", "uFresnelE", "uCrateTint", "uCrateC", "uLiquidFlow", "uLiquidUV", "uFlatSurface", "uFlatColour", "uFlatSpec", "uFlatF0", "uBasicFlatColor", "uBasicFlatEmissionScale", "uVictorReticle", "uTexReticle", "uHasReticle", "uReticleP", "uReticleF0",
    "uHair", "uHairA", "uHairB", "uHairP",
    "uSkinKind", "uSkinA", "uSkinB", "uSkinC",
    "uLinearZ", "uZaFresnel", "uZaFresnelPower",
    "uGlowKind", "uGlowColour", "uGlowP", "uTexGlowParallax", "uHasGlowParallax", "uSrgbGlowParallax", "uSrgbGlowMask",
    "uVehicle", "uTexVehicleP2", "uHasVehicleP2", "uSrgbVehicleP2", "uVehicleA", "uVehicleB", "uVehicleP",
    "uBngKind", "uBngColour", "uBngP", "uBngDetail", "uTexBngDetail", "uHasBngDetail",
    "uTexP", "uHasP", "uSrgbP", "uPick", "uSpecTint", "uTint", "uTintA", "uTintB", "uTintP", "uTintM",
    "uTintVariant", "uTintPalette", "uTintPaletteBlend", "uTintDetailP", "uTintWorldOrigin",
    "uTexTintDetail", "uHasTintDetail", "uSrgbTintDetail", "uTexH", "uHasH", "uArchSequence", "uTexSequence", "uHasSequence", "uArchColour", "uArchP", "uArchPhase",
    "uFacingGlow", "uFacingGlowP", "uFacingGlowQ", "uZurkon", "uZurkonP", "uZurkonQ", "uZurkonGlow", "uZurkonTint", "uSrgbZurkonTint", "uBrightCentre", "uBrightWhite", "uBrightEdge", "uBrightColour", "uBrightP",
    "uSceneGeometry", "uPreviewLightPos", "uPreviewLightColour", *LIGHTING_UNIFORMS)
GLASS_UNIFORMS = ("uSkin", "uBoneTex", "uBoneWidth", "uKind", "uA", "uB", "uC", "uD", "uE",
                  "uWaterHeightA", "uWaterHeightB", "uHasWaterHeights", "uTexN", "uHasN", "uTexP", "uHasP", "uSrgbP",
                  "uW", "uWaterFoamA", "uWaterFoamB", "uHasWaterFoam", "uWaterFoamSrgbA", "uWaterFoamSrgbB",
                  "uSceneDepth", "uHasSceneDepth", "uSceneDepthInfo", "uSceneColour", "uHasSceneColour",
                  "uScreenNoiseA", "uScreenNoiseB", "uScreenSrgbN", "uScreenSrgbA", "uScreenSrgbB",
                  "uTexWindowMask", "uTexWindowN1", "uTexWindowN2", "uTexWindowC", "uHasWindowMask", "uHasWindowN1",
                  "uHasWindowN2", "uHasWindowC", "uSrgbWindowMask", "uSrgbWindowC", "uHasUV1", "uWindowP",
                  "uProbeOn", "uProbeSel", "uProbeAtlas", "uProbeAtlasGrid", *LIGHTING_UNIFORMS)

# Level viewer: one draw per model and material for all its instances. The zone's row-vector
# instance matrix arrives as four per-instance attributes (rows; docs/levels.md), in texcoord
# 2-5's aliased slots, which no shader reads. Geometry and matrices stay in native Y-up space;
# the camera matrix carries the presentation basis.
INSTANCE_ATTRIBUTES = {"aInst0": 10, "aInst1": 11, "aInst2": 12, "aInst3": 13, "aRockAlpha": ROCK_ALPHA_ATTRIBUTE, "aGroundBlend": GROUND_BLEND_ATTRIBUTE, "aStaticPackedVector": STATIC_VECTOR_ATTRIBUTE, "aUV1": UV1_ATTRIBUTE}
INSTANCED_VERTEX = """
#version 120
attribute vec4 aInst0; attribute vec4 aInst1; attribute vec4 aInst2; attribute vec4 aInst3;
attribute float aRockAlpha; attribute vec3 aGroundBlend;
attribute vec3 aStaticPackedVector;
varying vec3 vGroundBlend;
varying vec3 vPos; varying vec3 vNrm; varying vec2 vUV;
varying vec3 vTintWorldPos; varying vec3 vTintWorldNrm; varying vec3 vTintViewOffset; varying vec3 vTintWorldTan;
varying mat3 vNativeToView;
varying float vRockAlpha; varying vec3 vStaticPackedVector;
varying vec3 vTangent; varying float vTangentSign;   // the level viewer draws no tangent stream: zero keeps the derivative frame
attribute vec2 aUV1; varying vec2 vUV1;   // second UV pair (read by the window glass rule only)
void main() {
    vTangent = vec3(0.0); vTintWorldTan = vec3(0.0); vTangentSign = 0.0;
    vRockAlpha = aRockAlpha * aRockAlpha; // zone position-keyed colour alpha (inferred), else 1
    vGroundBlend = vec3(aGroundBlend.xy * aGroundBlend.xy * aGroundBlend.z, aGroundBlend.z);
    vec3 a = aInst0.xyz, b = aInst1.xyz, c = aInst2.xyz;
    vec3 p = gl_Vertex.x * a + gl_Vertex.y * b + gl_Vertex.z * c + aInst3.xyz;
    // Columns b x c, c x a, a x b = det * inverse-transpose: exact for the zones' sheared and
    // mirrored instances once the determinant's sign is restored.
    vec3 n = mat3(cross(b, c), cross(c, a), cross(a, b)) * gl_Normal * sign(dot(a, cross(b, c)));
    float la = dot(a, a), lb = dot(b, b), lc = dot(c, c);
    float det = dot(a, cross(b, c));
    mat3 cofactors = mat3(cross(b, c), cross(c, a), cross(a, b));
    // Experimental source-selector preview: compare squared axis lengths, then
    // use the source CPU helper's linear fast path or inverse-transpose branch.
    if (abs(la - lb) < 0.001 && abs(la - lc) < 0.001) {
        vStaticPackedVector = aStaticPackedVector.x * a + aStaticPackedVector.y * b + aStaticPackedVector.z * c;
    } else if (abs(det) >= 0.00000095367431640625) {
        vStaticPackedVector = (cofactors * aStaticPackedVector) / det;
    } else {
        vStaticPackedVector = cofactors * aStaticPackedVector;
    }
    vTintWorldPos = p; vTintWorldNrm = n;   // native Y-up world space, as the tint writers read it
    vec4 view = gl_ModelViewMatrix * vec4(p, 1.0);
    vTintViewOffset = (gl_ModelViewMatrixInverse * vec4(view.xyz, 0.0)).xyz;   // p minus the camera, native world
    vPos = view.xyz; vNrm = gl_NormalMatrix * n; vUV = gl_MultiTexCoord0.xy; vUV1 = aUV1;
    vNativeToView = gl_NormalMatrix;
    gl_Position = gl_ProjectionMatrix * view;
}
"""
# Level viewer click-to-identify: each model drawn in a flat id colour into the back buffer.
# Leaf cut-out materials sample `_c` alpha so a click passes through their holes (uPickCut = 0: off).
PICK_FRAGMENT = """
#version 120
uniform vec3 uPickColour;
uniform sampler2D uTexC; uniform float uPickCut;
varying vec2 vUV;
void main() {
    if (uPickCut > 0.0 && texture2D(uTexC, vUV).a < uPickCut) discard;
    gl_FragColor = vec4(uPickColour, 1.0);
}
"""
# Level sky (nwo/levels/sky.py), drawn around the camera before the level: native Y-up
# positions (the modelview holds only the camera rotation), DirectX-convention UV0.
SKY_VERTEX = """
#version 120
varying vec3 vDir; varying vec2 vUV;
void main() { vDir = gl_Vertex.xyz; vUV = gl_MultiTexCoord0.xy; gl_Position = ftransform(); }
"""
# uSkyMode 0: clear sky, colour by elevation from the profile (uProfile, uProfileStep degrees per bin).
# uSkyMode 1: port of the Rk_Sky_Dome cloud fragment shader 0x8d3c81d0. uP[0..5] hold its constant
# dwords 0-22; uSunRay is the atmosphere's sun ray (native). Engine inputs use presentation values:
# time 0, alpha multiplier 1, alpha-test threshold 0. The stars term (dword 22) is not ported. The shader
# ends in mix(fogColour, lit, T) with T a vertex output (undecoded: the dome's vertex shader is not in the
# cache). Inferred, not decoded: T is the level's height fog (uFog*, nwo.levels.fog) of a point
# SKY_FOG_DISTANCE along the view ray from the camera, i.e. the dome at infinity.
# uSkyMode 2: port of the rk_sky_dome_flat pixel program 0xdc0d410d (the Aridia nebula; nwo.levels.sky.flat_constants,
# docs/levels.md "Flat nebula dome"): uDome is the nebula, uNoise the star texture, uP[0..3] the constant dwords 0-14.
# Not ported: the clock (frozen at 0), the vertex alpha (1) and the fog blend T (vertex output, undecoded, taken as 1,
# so the engine fog colour CB0[112..114] never mixes in). The program blends over the atmosphere's clear sky, whose
# scattering tables are undecoded; with no clear sky (uSkyOpaque) the dome is drawn over black.
SKY_FRAGMENT = """
#version 120
const float PI = 3.14159265;
vec3 linear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
// @lighting
varying vec3 vDir; varying vec2 vUV;
uniform int uSkyMode;
uniform vec3 uProfile[15]; uniform float uProfileStep;
uniform sampler2D uDome; uniform sampler2D uNoise; uniform bool uDomeSrgb; uniform bool uNoiseSrgb;
uniform vec4 uP[6]; uniform vec3 uSunRay; uniform int uSkyOpaque;
uniform int uFogOn; uniform vec3 uFogColour;
uniform vec4 uFogA; uniform vec4 uFogB; uniform vec4 uFogAlpha; uniform vec4 uFogBeta;
uniform vec4 uFogMisc;   // as in FOG: horizontal-ray c88, c89, exponent, start distance
const float SKY_FOG_DISTANCE = 10000.0;   // beyond about 3000 units the result no longer changes (Novalis)
// The FOG transmittance of the point SKY_FOG_DISTANCE away along the native direction dir (y is height).
float skyFogTransmittance(vec3 dir) {
    float dist = SKY_FOG_DISTANCE, dy = dist * dir.y, tau;
    if (abs(dy) < 0.05) {
        tau = uFogMisc.x * dist + uFogMisc.y;
    } else {
        float hs = uFogMisc.w * dy / dist;
        vec4 ramp_s = clamp(uFogA * hs + uFogB, 0.0, 1.0);
        vec4 ramp_e = clamp(uFogA * dy + uFogB, 0.0, 1.0);
        vec4 part = uFogAlpha * (ramp_e * ramp_e - ramp_s * ramp_s) + uFogBeta * (ramp_e - ramp_s);
        tau = dist / dy * (part.x + part.y + part.z + part.w);
    }
    if (tau > 0.0) tau = pow(tau, uFogMisc.z);
    return clamp(exp2(-tau), 0.0, 1.0);
}
// Sky-only display transform (visual calibration, not decoded; docs/levels.md "Sky"): Khronos PBR Neutral
// (as display() with uTonemap 1) at SKY_EXPOSURE. Against one in-game Novalis frame the captured clear sky
// (probe units) came out 0.8 to 0.85 of the displayed linear value in every channel, which a near-linear curve
// reproduces and the ACES fit (brighter and paler in the mid-tones) does not.
const float SKY_EXPOSURE = 0.9;
vec3 skyDisplay(vec3 color) {
    if (uTonemap == 2) return display(color);   // the captured game display chain (display()), exposure included
    color *= uExposure * SKY_EXPOSURE;
    float x = min(color.r, min(color.g, color.b));
    color -= x < 0.08 ? x - 6.25 * x * x : 0.04;
    float peak = max(color.r, max(color.g, color.b));
    if (peak >= 0.76) {
        float newPeak = 1.0 - 0.0576 / (peak - 0.52);
        color *= newPeak / peak;
        color = mix(color, vec3(newPeak), 1.0 - 1.0 / (0.15 * (peak - newPeak) + 1.0));
    }
    color = clamp(color, 0.0, 1.0);
    return vec3(srgbEncode(color.r), srgbEncode(color.g), srgbEncode(color.b));
}
float P(int i) { return uP[i / 4][i - 4 * (i / 4)]; }
vec4 fetch(sampler2D s, vec2 uv, bool srgb) { vec4 c = texture2D(s, uv); return srgb ? vec4(linear(c.rgb), c.a) : c; }
void main() {
    vec3 dir = normalize(vDir);
    if (uSkyMode == 3) { gl_FragColor = vec4(skyDisplay(vec3(0.0)), 1.0); return; }   // black behind an opaque flat dome
    if (uSkyMode == 0) {
        float x = clamp(degrees(asin(clamp(dir.y, -1.0, 1.0))) / uProfileStep - 0.5, 0.0, 14.0);
        int i = int(floor(x)), j = i < 14 ? i + 1 : 14;
        gl_FragColor = vec4(skyDisplay(mix(uProfile[i], uProfile[j], x - float(i))), 1.0);
        return;
    }
    if (uSkyMode == 2) {
        vec2 uv = vUV;
        vec4 neb = fetch(uDome, vec2(P(13) + P(14) * uv.x, P(12) + uv.y), uDomeSrgb);
        vec4 s6 = fetch(uNoise, vec2(5.5 * P(8) * uv.x, 4.0 * P(8) * uv.y), uNoiseSrgb);
        vec4 s7a = fetch(uNoise, 8.0 * uv, uNoiseSrgb);               // + 0.12 t on both axes, t = 0
        vec4 s7b = fetch(uNoise, vec2(uv.x, 1.1 + uv.y), uNoiseSrgb);
        float glow = P(9) * pow(clamp(-dot(uSunRay, dir), 0.0, 1.0), P(7));   // the sun-facing sign is the cloud dome's
        vec3 base = neb.rgb + vec3(P(0), P(1), P(2)) * glow;
        vec3 stars = clamp(vec3(P(4), P(5), P(6)) * s6.rgb * (P(3) * s6.r) * (-0.5 + 2.0 * neb.r + s7a.b * s7b.g), 0.0, 1.0);
        vec3 lit = P(11) * (base + stars);
        float cover = clamp(P(10) * (neb.r - 1.0) + 1.0, 0.0, 1.0);
        gl_FragColor = uSkyOpaque != 0 ? vec4(skyDisplay(lit * cover), 1.0) : vec4(skyDisplay(lit), cover);
        return;
    }
    float t = 0.0;
    float n0 = fetch(uNoise, vec2(26.0 * vUV.x + P(21) * t, 26.0 * vUV.y), uNoiseSrgb).x;
    vec2 d = vUV + 0.014 * n0;
    vec4 s3 = fetch(uDome, vec2(0.5 * d.x + P(3) + P(7) * t, d.y), uDomeSrgb);
    vec4 s4 = fetch(uDome, vec2(0.5 * d.x + P(11) + P(12) * t, d.y), uDomeSrgb);
    float r = s4.x, g = s4.y, b = s3.z, a = s3.w;
    float c = max(clamp(-dot(uSunRay, dir), 0.0, 1.0), 1e-6);
    float e1 = P(15) * (1.26 - 1.2 * P(14)) + 1.2 * P(14);
    float k = clamp(1.0 - 0.1 * P(19) * P(17) * pow(c, e1) * (g + a), 0.0, 1.0);
    vec3 A = vec3(P(0), P(1), P(2)), B = vec3(P(4), P(5), P(6)), C = vec3(P(8), P(9), P(10));
    vec3 rgb = k * (A * ((1.0 - a) * P(16) * r) + C * (P(18) * b) + B * (P(19) * pow(c, P(14)) * (r * (1.0 - a) + b)));
    float coverage = clamp(P(13) * (P(20) * (1.0 - a) * g + a), 0.0, 1.0);
    if (coverage + 1e-7 <= 0.0) discard;   // alpha test against the (presentation) threshold 0
    if (uFogOn != 0) rgb = mix(uFogColour, rgb, skyFogTransmittance(dir));   // the same fog colour as the geometry
    gl_FragColor = vec4(skyDisplay(rgb), coverage);
}
""".replace("// @lighting\n", LIGHTING)
SKY_UNIFORMS = (*LIGHTING_UNIFORMS, "uSkyMode", "uProfile", "uProfileStep", "uDome", "uNoise", "uDomeSrgb",
                "uNoiseSrgb", "uSunRay", "uSkyOpaque", *(f"uP[{i}]" for i in range(6)))

# Light-cone beams (nwo/levels/beams.py, nwo/levels/cone_shader.py): the game's pixel program 0xE8CDB312 of the
# gbl_amb_Light_Cone graphs, ported node for node (tests/test_cone_shader.py evaluates the translated DAG against it). The
# two-sided cone is drawn additive after the level, depth-tested without depth write. The inputs the game takes from its
# vertex stage and engine: u, v the model's UV0; the normal and eye vector from the view-space geometry; T the level's
# height fog (uFog*) at the fragment, as the surface programs apply it (inferred: the game's T is a vertex output); the
# scene depth from a copy of the depth buffer (uBeamDepth) against the fragment's view depth (POS_W); the noise texture
# fx_noisetile01 (uBeamNoise) at time uBeamTime (0: frozen). vC.rgb is the cone's colour times BEAM_GAIN (amplitude CB0[115]
# times the particle colour, undecoded in magnitude) and vC.a the opacity that takes the place of attribute0.w. The game
# adds the result to its HDR scene before exposure and tonemap; this adds display(light) - display(0) to the display-referred
# level, which is exact only on a black background.
BEAM_VERTEX = """
#version 120
varying vec3 vN; varying vec3 vPos; varying vec2 vUV; varying vec4 vC;
void main() {
    vec4 p = gl_ModelViewMatrix * gl_Vertex;
    vN = gl_NormalMatrix * gl_Normal; vPos = p.xyz; vC = gl_Color; vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ProjectionMatrix * p;
}
"""
BEAM_FRAGMENT = """
#version 120
const float PI = 3.14159265;
varying vec3 vN; varying vec3 vPos; varying vec2 vUV; varying vec4 vC;
// @lighting
uniform sampler2D uBeamNoise; uniform sampler2D uBeamDepth;
uniform vec2 uBeamViewport; uniform vec2 uBeamNearFar; uniform float uBeamTime;
float beamViewDepth(float d) {
    float zn = d * 2.0 - 1.0;
    return 2.0 * uBeamNearFar.x * uBeamNearFar.y / ((uBeamNearFar.y + uBeamNearFar.x) - zn * (uBeamNearFar.y - uBeamNearFar.x));
}
void main() {
    float u = vUV.x, v = vUV.y;
    vec3 N = normalize(vN), E = normalize(-vPos);
    float nv = clamp(dot(N, E) * (gl_FrontFacing ? 1.0 : -1.0), 0.0, 1.0);
    float facing = clamp(1.0 - (1.001 - nv) * (1.001 - nv), 0.0, 1.0);
    float a = abs(1.0 - u);
    float fade = clamp(1.0 - exp2(100.0 * log2(max(a, 1e-30))), 0.0, 1.0) * min(1.0, a);
    float noise = texture2D(uBeamNoise, vec2(u * 0.01 + 0.005 * uBeamTime, v + 0.005 * uBeamTime)).r;
    float scene = beamViewDepth(texture2D(uBeamDepth, gl_FragCoord.xy / uBeamViewport).r);
    float soft = clamp((scene + vPos.z) * (3.0 - 2.7 * u), 0.0, 1.0);
    float p = clamp(fade * (0.8 * noise + 0.2) * facing * soft, 0.0, 1.0);
    float hot = 20.0 * fade * fade * fade * fade;
    float T = uFogOn != 0 ? fogTransmittance() : 1.0;
    vec3 rgb = T * vC.rgb * (1.0 + hot) + (1.0 - T) * (uFogOn != 0 ? uFogColour : vec3(0.0));
    float alpha = clamp(vC.a * p, 0.0, 1.0);
    vec3 added = max(display(rgb * alpha) - display(vec3(0.0)), 0.0);
    gl_FragColor = vec4(added, 1.0);
}
""".replace("// @lighting\n", LIGHTING + FOG)
BEAM_UNIFORMS = (*LIGHTING_UNIFORMS, "uBeamNoise", "uBeamDepth", "uBeamViewport", "uBeamNearFar", "uBeamTime")


# Model-viewer idle-effect sprites (nwo/viewer/idle_effect.py): the decoded pixel programs of the health crate's
# pup_health_crate_idle effect, drawn as view-space quads alpha-over (SRC_ALPHA / ONE_MINUS_SRC_ALPHA). As in the game they
# blend in HDR: the viewport draws the crate, its panes and these quads into a float target with display() bypassed
# (uTonemap 4) and HDR_RESOLVE_FRAGMENT tonemaps the result once. uEffectKind: 0 glow_simp_soft EBC94A93, 1 flare_round 5FE9EF08, 2 flare_square B1310A54,
# 3 glow_spin 41E80E53, 4 shockwave 094D0CAE; and the holocon holograms (nwo/viewer/holocon_effect.py, runtime programs
# captured on the weapon vendor): 5 icon 7628b331, 6 rays c5646808. P2 = uEffectColour, a = uEffectAlpha (with the distance fade),
# attribute0.z = uEffectDiscard, A = uEffectAmplitude (CB0[115], a presentation value). Taken as 1 (labelled): fog
# transmittance Tf, the lit-path factor L (unlit particles), the shockwave depth term (no scene depth here) and the
# shockwave instance colour rec[44..46]; the frame time CB0[99] is 0. The soft-depth term sat(2.5 dz / s) is 1 for the
# health crate; on a holocon glow (uEffectSoftSize s > 0) dz is the depth along the view ray from the glow to the plane
# uEffectSoftPlane (view space n, -n.p), the emitter plane standing in for scene depth as in the Blender glow material.
# The Nefarious mech rocket flame (nwo/viewer/mech_flame_effect.py, archive program 61e4c390, captured as fde05ee2): 10, a
# mesh drawn alpha-over and depth-tested, the noise at (u, 0.5 v - 2 CB0[99]), uEffectColour = the component's grey L.
# The holocard glow (nwo/viewer/holocard_effect.py, runtime programs captured on a holocard, drawn additive): 7 glow quad
# cb954073 (vN = the quad's view-space corner normals), 8 ethereal cloud 06ceb217, 9 sparkle 59399868; uEffectTime = CB0[99].
EFFECT_VERTEX = """
#version 120
varying vec2 vUV; varying vec3 vPos; varying vec3 vN;
void main() { vUV = gl_MultiTexCoord0.xy; vPos = gl_Vertex.xyz; vN = gl_Normal; gl_Position = gl_ProjectionMatrix * gl_Vertex; }
"""
EFFECT_FRAGMENT = """
#version 120
const float PI = 3.14159265;
varying vec2 vUV; varying vec3 vPos; varying vec3 vN;
// @lighting
uniform vec4 uEffectSoftPlane; uniform float uEffectSoftSize;
uniform int uEffectKind; uniform vec3 uEffectColour; uniform float uEffectAlpha; uniform float uEffectDiscard;
uniform float uEffectAmplitude; uniform float uEffectMaskWeight;
uniform sampler2D uEffectNoise; uniform sampler2D uEffectSpin; uniform sampler2D uEffectRing;
uniform sampler2D uHoloIcon; uniform sampler2D uHoloBackground; uniform sampler2D uHoloScan; uniform sampler2D uHoloTrigger;
uniform sampler2D uHoloLaser;
uniform vec4 uHoloOffsetsRB; uniform vec2 uHoloOffsetG; uniform float uHoloHue; uniform vec3 uHoloFrame;   // time, CB0[107], seed
uniform sampler2D uCardGlow; uniform sampler2D uCardNoise; uniform sampler2D uCardSmoke; uniform sampler2D uCardSparkle;
uniform sampler2D uFlameNoise;
uniform float uEffectTime; uniform vec3 uEffectFace;
void main() {
    vec2 c = vUV - 0.5; float r = length(c);
    float A = uEffectAmplitude, L = 1.0, soft = 1.0;
    if (uEffectSoftSize > 0.0) {     // dz along the view ray (view space, eye at 0) to the plane; 1 where the ray leaves it
        vec3 dir = normalize(vPos); float den = dot(dir, uEffectSoftPlane.xyz);
        if (den < 0.0) soft = clamp(2.5 * (-(dot(uEffectSoftPlane.xyz, vPos) + uEffectSoftPlane.w) / den) / uEffectSoftSize, 0.0, 1.0);
    }
    float g = clamp(1.001001 * pow(abs(1.0 - r), 10.0) - 0.0010010011, 0.0, 1.0);
    vec3 rgb; float alpha;
    if (uEffectKind == 0) {          // EBC94A93: discard g < 1e-5; rgb = 2A P2 (0.45 g + L)
        if (g < 1e-5) discard;
        rgb = 2.0 * A * uEffectColour * (uEffectMaskWeight * g + L); alpha = clamp(uEffectAlpha * clamp(g * soft, 0.0, 1.0), 0.0, 1.0);
    } else if (uEffectKind == 1) {   // 5FE9EF08: discard g < 1e-3; rgb = 2A P2 L
        if (g < 0.001) discard;
        rgb = 2.0 * A * uEffectColour * L; alpha = clamp(uEffectAlpha * g, 0.0, 1.0);
    } else if (uEffectKind == 2) {   // B1310A54: g = sat(4 sat(0.4 u(1-u)) sat(v(1-v))); rgb = 2A P2 (1.0 g + L)
        float q = clamp(4.0 * clamp(0.4 * (vUV.x - vUV.x * vUV.x), 0.0, 1.0) * clamp(vUV.y - vUV.y * vUV.y, 0.0, 1.0), 0.0, 1.0);
        if (q < 0.001) discard;
        float s = q * soft;
        rgb = 2.0 * A * uEffectColour * (uEffectMaskWeight * s + L); alpha = clamp(uEffectAlpha * s, 0.0, 1.0);
    } else if (uEffectKind == 3) {   // 41E80E53: noise-warped spin texture, radial falloff; rgb = P2 (L + 1), no A
        float n = texture2D(uEffectNoise, vec2(0.15913431 * atan(c.y, c.x), 4.95 * r)).r;
        float m = texture2D(uEffectSpin, vUV + 0.1 * n).r;
        m = clamp(m - m * clamp(1.5384616 * sqrt(r), 0.0, 1.0), 0.0, 1.0);
        if (m < uEffectDiscard) discard;
        rgb = uEffectColour * (L + 1.0); alpha = clamp(uEffectAlpha * m, 0.0, 1.0);
    } else if (uEffectKind == 5) {   // 7628b331 holocon icon (nwo/viewer/holocon_effect.py): split icon, trigger glitch, scan lines
        float t = uHoloFrame.x, rnd = uHoloFrame.y, seed = uHoloFrame.z;
        float s0 = clamp(texture2D(uHoloIcon, vUV + uHoloOffsetsRB.xy).r, 0.0, 1.0);
        float s1 = clamp(texture2D(uHoloIcon, vUV + uHoloOffsetG).r, 0.0, 1.0);
        float s2 = clamp(texture2D(uHoloIcon, vUV + uHoloOffsetsRB.zw).r, 0.0, 1.0);
        float f = texture2D(uHoloTrigger, vec2(1.0 + 0.1 * t + seed, 0.5)).r;
        float glitch = rnd * seed < 0.001 ? 0.01 : 0.0;
        float d = 0.01 * (texture2D(uHoloScan, vec2(vUV.x, 2.0 * vUV.y + 0.2 * t)).g + texture2D(uHoloScan, vec2(vUV.x, vUV.y + 0.25 * t)).g
                          + f * texture2D(uHoloBackground, vUV + 0.5 * rnd).r);
        vec2 ud = vUV + glitch + d;
        float icon = texture2D(uHoloIcon, ud).r;
        float mraw = (0.3 * s0 + 0.59 * s1 + 0.11 * s2) * f + icon;
        float m = clamp(mraw, 0.0, 1.0);
        if (m < uEffectDiscard) discard;
        float E = 0.25 * texture2D(uHoloBackground, vUV).b + icon + f * texture2D(uHoloBackground, ud + 0.5 * rnd).r
                + 0.841 * texture2D(uHoloScan, vec2(vUV.x + seed, 5.0 * vUV.y + 0.1 * t)).g;
        vec3 C = vec3(0.00151763 + 0.99848235 * uHoloHue, 0.43415365 - 0.42117062 * uHoloHue, 1.0 - uHoloHue);
        vec3 split = vec3(1.0) + f * (vec3(s0, s1, s2) - 1.0);
        rgb = 10.0 * A * C * E * split * (L + mraw); alpha = clamp(uEffectAlpha * m, 0.0, 1.0);
    } else if (uEffectKind == 6) {   // c5646808 holocon rays: laser cone mask r; rgb = A P2 (L + 5 r), soft-depth term 1
        float r = clamp(texture2D(uHoloLaser, vUV).r, 0.0, 1.0);
        if (r < uEffectDiscard) discard;
        rgb = A * uEffectColour * (L + 5.0 * r); alpha = clamp(uEffectAlpha * r, 0.0, 1.0);
    } else if (uEffectKind == 7 || uEffectKind == 8 || uEffectKind == 9) {   // holocard glow: rgb = 2A P2 m (1 + L), alpha sat(a m)
        float m;
        if (uEffectKind == 7) {      // cb954073: rim facing f x (glow.r + 0.5 glow.g sat(1.1111 n - 0.1111)), n polar noise rings
            float n = texture2D(uCardNoise, vec2(0.15913431 * atan(c.y, c.x), r - 0.1 * uEffectTime)).r;
            vec4 g = texture2D(uCardGlow, vUV);
            vec3 E = normalize(-vPos);   // the normal turns toward the eye on the back face (uEffectFace: the quad's +Z)
            float f = clamp(dot(normalize(vN) * (dot(uEffectFace, E) >= 0.0 ? 1.0 : -1.0), E), 0.0, 1.0);
            m = clamp((1.0 - abs(1.001 - f)) * (g.r + 0.5 * g.g * clamp(1.1111112 * n - 0.11111112, 0.0, 1.0)), 0.0, 1.0);
        } else if (uEffectKind == 8) {   // 06ceb217: smoke.r x the soft-depth term (1: no scene behind the card)
            m = clamp(texture2D(uCardSmoke, vUV).r * soft, 0.0, 1.0);
        } else {                         // 59399868: sparkle.r
            m = clamp(texture2D(uCardSparkle, vUV).r, 0.0, 1.0);
        }
        if (m <= 0.001 || m < uEffectDiscard) discard;
        rgb = 2.0 * A * uEffectColour * m * (1.0 + L); alpha = clamp(uEffectAlpha * m, 0.0, 1.0);
    } else if (uEffectKind == 10) {  // Nefarious mech rocket flame 61e4c390: rgb = 93 A L (q^2, |q|^0.75, |q|^0.01), alpha sat(a m)
        float n = texture2D(uFlameNoise, vec2(vUV.x, 0.5 * vUV.y - 2.0 * uEffectTime)).r;
        float s = 1.0 - vUV.y, s0 = s - 0.15;
        float q = clamp(s0 * s0 * s0 * s0, 0.0, 1.0) + (0.3 * n - 0.15) * s;
        float m = clamp(q, 0.0, 1.0);
        if (m < uEffectDiscard) discard;
        float aq = max(abs(q), 1e-8);
        rgb = 93.0 * A * uEffectColour * vec3(q * q, pow(aq, 0.75), pow(aq, 0.01)); alpha = clamp(uEffectAlpha * m, 0.0, 1.0);
    } else {                         // 094D0CAE: ring texture; k = A C.r P2.r, R = 2k (2k + L), G/B = 2A P2 (2k + L)
        float m = clamp(texture2D(uEffectRing, vUV).r, 0.0, 1.0);
        if (m < uEffectDiscard) discard;
        float k = A * uEffectColour.r;
        rgb = vec3(2.0 * k, 2.0 * A * uEffectColour.g, 2.0 * A * uEffectColour.b) * (2.0 * k + L);
        alpha = clamp(uEffectAlpha * m, 0.0, 1.0);
    }
    gl_FragColor = vec4(display(rgb), alpha);
}
""".replace("// @lighting\n", LIGHTING)
EFFECT_UNIFORMS = (*LIGHTING_UNIFORMS, "uEffectKind", "uEffectColour", "uEffectAlpha", "uEffectDiscard", "uEffectAmplitude",
                   "uEffectMaskWeight", "uEffectNoise", "uEffectSpin", "uEffectRing", "uHoloIcon", "uHoloBackground", "uHoloScan",
                   "uHoloTrigger", "uHoloLaser", "uHoloOffsetsRB", "uHoloOffsetG", "uHoloHue", "uHoloFrame", "uEffectSoftPlane",
                   "uEffectSoftSize", "uCardGlow", "uCardNoise", "uCardSmoke", "uCardSparkle", "uEffectTime", "uEffectFace",
                   "uFlameNoise")


# Tonemap of the model viewer's float scene target (ModelViewport._hdr_begin / _hdr_resolve), used for frames with health
# crate panes, idle-effect quads or the turret barrier kinds (ModelViewport.HDR_FORWARD_KINDS) so that they alpha-blend in
# scene-linear colour and are tonemapped once, as the game's scene target is. RGB is the linear colour composited over black, A the blended coverage; a drawn depth is full cover.
# In the window, partly covered pixels (glass in front of no opaque surface, sprites past the silhouette) composite the
# viewer background behind them in scene-linear colour, as the game blends glass over its HDR scene: the background is taken
# as the scene-linear colour B that the selected tonemap displays as the background (display(B) = uHdrBackground, solved per
# channel by bisection), and the pixel is display(P + (1 - cover) B), written opaque. Only the UI background is a stand-in
# for a scene. uHdrStraight (the thumbnail renderer's transparent target, read back as straight alpha) has no background: it
# writes display(P) - display(0) (1 - cover) divided by max(cover, brightest channel), unblended, which keeps added light
# that exceeds its coverage (exact over black).
HDR_RESOLVE_VERTEX = """
#version 120
void main() { gl_Position = gl_Vertex; }
"""
HDR_RESOLVE_FRAGMENT = """
#version 120
const float PI = 3.14159265;
// @lighting
uniform sampler2D uHdrColour; uniform sampler2D uHdrDepth; uniform vec2 uHdrSize; uniform bool uHdrStraight;
uniform vec3 uHdrBackground;
uniform sampler2D uBloom; uniform bool uBloomOn;
// The composite's bloom (nwo/viewer/bloom.py): added to the tone-curve output before the sRGB encode and the grade. The
// other tonemaps are display-referred, so their bloom is added in linear light after undoing their encode (a stand-in).
vec3 srgbDecode(vec3 c) { return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, vec3(lessThanEqual(c, vec3(0.04045)))); }
vec3 displayBloom(vec3 color, vec3 bloom) {
    if (!uBloomOn) return display(color);
    // Rift Apart (nwo/games/rcra/bloom.py): CS_ToneMap adds its bloom texture to the scene radiance before the exposure.
    if (uTonemap == 3) return riftApartDisplay((color + bloom) * uExposure);
    if (uTonemap == 2) {
        color *= uExposure * GAME_EXPOSURE;
        vec3 t = clamp(vec3(gameCurve(color.r), gameCurve(color.g), gameCurve(color.b)) + bloom, 0.0, 1.0);
        return gameGrade(vec3(srgbEncode(t.r), srgbEncode(t.g), srgbEncode(t.b)));
    }
    vec3 t = clamp(srgbDecode(display(color)) + bloom, 0.0, 1.0);
    return vec3(srgbEncode(t.r), srgbEncode(t.g), srgbEncode(t.b));
}
// The scene-linear grey that display() maps to the background level v in one channel (display is monotonic in a grey).
float backdropLinear(float v, int channel) {
    if (v <= display(vec3(0.0))[channel]) return 0.0;
    float lo = -24.0, hi = 8.0;   // log2 of the scene-linear colour
    for (int i = 0; i < 24; i++) {
        float mid = 0.5 * (lo + hi);
        if (display(vec3(exp2(mid)))[channel] < v) lo = mid; else hi = mid;
    }
    return exp2(0.5 * (lo + hi));
}
void main() {
    vec2 uv = gl_FragCoord.xy / uHdrSize;
    vec4 hdr = texture2D(uHdrColour, uv);
    float cover = texture2D(uHdrDepth, uv).r < 1.0 ? 1.0 : clamp(hdr.a, 0.0, 1.0);
    vec3 P = max(hdr.rgb, 0.0);
    vec3 bloom = uBloomOn ? max(texture2D(uBloom, uv).rgb, 0.0) : vec3(0.0);
    if (cover <= 0.0 && (uHdrStraight || max(P.r, max(P.g, P.b)) <= 0.0) && max(bloom.r, max(bloom.g, bloom.b)) <= 0.0) discard;
    if (!uHdrStraight) {
        vec3 B = cover < 1.0 ? vec3(backdropLinear(uHdrBackground.r, 0), backdropLinear(uHdrBackground.g, 1),
                                    backdropLinear(uHdrBackground.b, 2)) : vec3(0.0);
        gl_FragColor = vec4(displayBloom(P + (1.0 - cover) * B, bloom), 1.0);
        return;
    }
    vec3 rgb = max(displayBloom(P, bloom) - displayBloom(vec3(0.0), vec3(0.0)) * (1.0 - cover), 0.0);
    // Straight alpha cannot hold light added over a thin coverage (an emissive pane at alpha 19/255): the alpha is raised to
    // the brightest channel so that the image composites to the same colour over black (rgb / a' times a' = rgb).
    float straightCover = clamp(max(cover, max(rgb.r, max(rgb.g, rgb.b))), 1e-6, 1.0);
    gl_FragColor = vec4(min(rgb / straightCover, 1.0), straightCover);
}
""".replace("// @lighting\n", LIGHTING)
HDR_RESOLVE_UNIFORMS = (*LIGHTING_UNIFORMS, "uHdrColour", "uHdrDepth", "uHdrSize", "uHdrStraight", "uHdrBackground", "uBloom", "uBloomOn")


# Level viewer scorch-mark decals (nwo.levels.decals): the zone's pre-clipped `wpn_explosion_scorchmark` meshes, drawn after the
# level with premultiplied alpha over, depth-tested with no depth write. The graph's two named textures are decoded: the scorch mask
# (R, BC4) darkens the surface by its value, the ember map (R, BC4) adds light. Inferred, not decoded: the graph's pixel program
# (it also samples fx_noise_blobby_01, left out), the ember colour and gain (SCORCH_EMBER) and the blend. Added in display space.
SCORCH_VERTEX = """
#version 120
varying vec2 vUV;
void main() {
    vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ProjectionMatrix * (gl_ModelViewMatrix * gl_Vertex);
}
"""
SCORCH_FRAGMENT = """
#version 120
varying vec2 vUV;
uniform sampler2D uDecalMask; uniform sampler2D uDecalEmissive; uniform vec3 uEmber;
void main() {
    float mask = texture2D(uDecalMask, vUV).r;
    float ember = texture2D(uDecalEmissive, vUV).r;
    gl_FragColor = vec4(uEmber * ember, mask);
}
"""
SCORCH_UNIFORMS = ("uDecalMask", "uDecalEmissive", "uEmber")
SCORCH_EMBER = (1.0, 0.35, 0.05)


class ShaderError(RuntimeError):
    pass


# Linked program binaries (glGetProgramBinary), keyed by the shader sources, attribute bindings and the
# driver's vendor/renderer/version strings. Any failure falls back to compiling from source.
PROGRAM_CACHE_DIR = Path(__file__).resolve().parents[2] / '.cache' / 'gl_programs'
PROGRAM_CACHE_VERSION = 1


def program_cache_key(vertex_source, fragment_source, attributes, driver):
    """Hex key of one program for one driver (``driver``: vendor, renderer and version bytes)."""
    import hashlib
    digest = hashlib.sha256(repr((PROGRAM_CACHE_VERSION, driver, sorted(attributes.items()))).encode())
    for text in (vertex_source, fragment_source):
        digest.update(b'\0' + text.encode())
    return digest.hexdigest()[:40]


def read_program_binary(path):
    """(binary format, bytes) stored by write_program_binary, or None."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if len(data) < 12 or data[:4] != b'RCPB':
        return None
    binary_format, size = struct.unpack_from('<II', data, 4)
    return (binary_format, data[12:]) if size == len(data) - 12 and size else None


def write_program_binary(path, binary_format, blob):
    """Atomic write (temporary file + rename); errors only lose the speed-up."""
    import os
    import threading
    path = Path(path)
    temp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident():x}.tmp')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp.write_bytes(b'RCPB' + struct.pack('<II', binary_format, len(blob)) + bytes(blob))
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass


class Shading:
    """GL 2.0 entry points and one linked program per skeleton size."""

    NAMES = {
        "glCreateShader": (ctypes.c_uint, [ctypes.c_uint]),
        "glShaderSource": (None, [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]),
        "glCompileShader": (None, [ctypes.c_uint]),
        "glGetShaderiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glGetShaderInfoLog": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p]),
        "glCreateProgram": (ctypes.c_uint, []),
        "glAttachShader": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glBindAttribLocation": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p]),
        "glLinkProgram": (None, [ctypes.c_uint]),
        "glGetProgramiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glGetProgramInfoLog": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p]),
        "glUseProgram": (None, [ctypes.c_uint]),
        "glDeleteProgram": (None, [ctypes.c_uint]),
        "glDeleteShader": (None, [ctypes.c_uint]),
        "glGetUniformLocation": (ctypes.c_int, [ctypes.c_uint, ctypes.c_char_p]),
        "glUniform1i": (None, [ctypes.c_int, ctypes.c_int]),
        "glUniform1f": (None, [ctypes.c_int, ctypes.c_float]),
        "glUniform2f": (None, [ctypes.c_int, ctypes.c_float, ctypes.c_float]),
        "glUniform3f": (None, [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]),
        "glUniform4f": (None, [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]),
        "glUniform3fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
        "glUniform4fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
        "glUniform2fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
        "glUniform1fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
        "glUniformMatrix3fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_ubyte, ctypes.c_void_p]),
        "glUniformMatrix4fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_ubyte, ctypes.c_void_p]),
        "glVertexAttribPointer": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_ubyte, ctypes.c_int, ctypes.c_void_p]),
        "glEnableVertexAttribArray": (None, [ctypes.c_uint]),
        "glDisableVertexAttribArray": (None, [ctypes.c_uint]),
        "glVertexAttrib4f": (None, [ctypes.c_uint, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]),
        "glActiveTexture": (None, [ctypes.c_uint]),
    }

    # GL 4.1 / ARB_get_program_binary; without them programs are always compiled from source.
    BINARY_NAMES = {
        "glGetProgramBinary": (None, [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]),
        "glProgramBinary": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_int]),
        "glProgramParameteri": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]),
    }
    program_cache = True   # class switch for the on-disk program binaries

    def __init__(self, gl):
        gl.wglGetProcAddress.argtypes = [ctypes.c_char_p]
        gl.wglGetProcAddress.restype = ctypes.c_void_p
        for name, (result, arguments) in self.NAMES.items():
            address = gl.wglGetProcAddress(name.encode())
            if not address:
                raise ShaderError(f"OpenGL 2.0 function {name} is unavailable")
            setattr(self, name, ctypes.WINFUNCTYPE(result, *arguments)(address))
        gl.glGetString.restype = ctypes.c_char_p
        extensions = (gl.glGetString(0x1F03) or b'').split()
        self.supports_parallax = b'GL_ARB_shader_texture_lod' in extensions
        self.programs = {}
        # Links started without waiting (native_program and fur_shell_program with wait=False): key -> its pending link;
        # finished by poll_links. A failed one keeps its ShaderError, raised when the program is asked for again.
        self.pending, self.failed = {}, {}
        # KHR/ARB_parallel_shader_compile: the driver compiles and links on its own threads and reports completion,
        # so a link costs the window nothing. Without it a pending link is linked by poll_links, one per call.
        self.parallel = False
        for extension, suffix in ((b'GL_KHR_parallel_shader_compile', b'KHR'), (b'GL_ARB_parallel_shader_compile', b'ARB')):
            address = gl.wglGetProcAddress(b'glMaxShaderCompilerThreads' + suffix) if extension in extensions else None
            if address:
                ctypes.WINFUNCTYPE(None, ctypes.c_uint)(address)(0xFFFFFFFF)   # as many threads as the driver offers
                gl.glGetError()
                self.parallel = True
                break
        self.binary = None
        try:
            functions = {}
            for name, (result, arguments) in self.BINARY_NAMES.items():
                address = gl.wglGetProcAddress(name.encode())
                if not address:
                    raise LookupError(name)
                functions[name] = ctypes.WINFUNCTYPE(result, *arguments)(address)
            count = ctypes.c_int(0)
            gl.glGetIntegerv.argtypes = [ctypes.c_uint, ctypes.c_void_p]
            gl.glGetIntegerv(0x87FE, ctypes.byref(count))   # GL_NUM_PROGRAM_BINARY_FORMATS
            driver = tuple(gl.glGetString(code) or b'' for code in (0x1F00, 0x1F01, 0x1F02))   # vendor, renderer, version
            if count.value > 0 and all(driver):
                self.binary = dict(functions, driver=driver)
            gl.glGetError()
        except Exception:
            self.binary = None

    def _compile(self, kind, source):
        shader = self.glCreateShader(kind)
        text = ctypes.c_char_p(source.encode())
        self.glShaderSource(shader, 1, ctypes.byref(text), None)
        self.glCompileShader(shader)
        ok = ctypes.c_int(0)
        self.glGetShaderiv(shader, 0x8B81, ctypes.byref(ok))   # COMPILE_STATUS
        if not ok.value:
            log = ctypes.create_string_buffer(4096)
            self.glGetShaderInfoLog(shader, 4096, None, log)
            raise ShaderError(log.value.decode(errors="replace"))
        return shader

    def _link(self, vertex_source, fragment_source, attributes, names, key=None, wait=True):
        """(program, uniform locations): from the binary cache, or compiled and linked from source. With ``wait`` False
        a program the cache does not hold is started under ``key`` (``pending``) and None returned; poll_links finishes it."""
        cache = None
        if self.binary and self.program_cache:
            cache = PROGRAM_CACHE_DIR / f"{program_cache_key(vertex_source, fragment_source, attributes, self.binary['driver'])}.bin"
            program = self._load_binary(cache)
            if program:
                return program, {name: self.glGetUniformLocation(program, name.encode()) for name in names}
        if not wait:   # issued by poll_links: even a parallel compile costs the caller ~30 ms of driver work
            self.pending[key] = dict(sources=(vertex_source, fragment_source, attributes), names=names, cache=cache,
                                     program=0, shaders=())
            return None
        program = self._link_source(vertex_source, fragment_source, attributes, cache is not None)
        if cache is not None:
            self._save_binary(cache, program)
        return program, {name: self.glGetUniformLocation(program, name.encode()) for name in names}

    def _issue(self, link):
        """Compile and link a pending program without asking for its status (that would wait for the driver)."""
        vertex_source, fragment_source, attributes = link['sources']
        shaders = []
        for kind, source in ((0x8B31, vertex_source), (0x8B30, fragment_source)):
            shader = self.glCreateShader(kind)
            text = ctypes.c_char_p(source.encode())
            self.glShaderSource(shader, 1, ctypes.byref(text), None)
            self.glCompileShader(shader)
            shaders.append(shader)
        program = self.glCreateProgram()
        for shader in shaders:
            self.glAttachShader(program, shader)
        for name, location in attributes.items():
            self.glBindAttribLocation(program, location, name.encode())
        if link['cache'] is not None:
            self.binary["glProgramParameteri"](program, 0x8257, 1)   # GL_PROGRAM_BINARY_RETRIEVABLE_HINT
        self.glLinkProgram(program)
        link.update(program=program, shaders=tuple(shaders))

    def _link_done(self, link):
        """Whether a parallel link has finished (GL_COMPLETION_STATUS_KHR); asking never waits."""
        done = ctypes.c_int(0)
        self.glGetProgramiv(link['program'], 0x91B1, ctypes.byref(done))
        return bool(done.value)

    def _finish(self, key):
        """Complete the pending link ``key`` (waiting for the driver if it is still working): ``programs[key]``, or
        ``failed[key]`` with the compile or link log."""
        link = self.pending.pop(key)
        if not link['program']:
            self._issue(link)
        program, shaders = link['program'], link['shaders']
        ok = ctypes.c_int(0)
        self.glGetProgramiv(program, 0x8B82, ctypes.byref(ok))   # LINK_STATUS
        error = None
        if not ok.value:
            log = ctypes.create_string_buffer(4096)
            for shader in shaders:   # a compile error explains the failed link best
                self.glGetShaderiv(shader, 0x8B81, ctypes.byref(ok))
                if not ok.value:
                    self.glGetShaderInfoLog(shader, 4096, None, log)
                    break
            else:
                self.glGetProgramInfoLog(program, 4096, None, log)
            error = ShaderError(log.value.decode(errors="replace"))
        for shader in shaders:
            self.glDeleteShader(shader)
        if error is not None:
            self.glDeleteProgram(program)
            self.failed[key] = error
            return
        if link['cache'] is not None:
            self._save_binary(link['cache'], program)
        self.programs[key] = (program, {name: self.glGetUniformLocation(program, name.encode()) for name in link['names']})

    def poll_links(self, budget=0.0):
        """One step of the pending links, spending about ``budget`` seconds (at least one link's work): with parallel
        compiling, finish the links the driver is done with, then hand it more; without, link pending ones here. Returns
        how many finished (linked or failed). The context must be current."""
        import time
        finished, deadline = 0, time.perf_counter() + budget
        if not self.parallel:
            for key in list(self.pending):
                if finished and time.perf_counter() >= deadline:
                    break
                self._finish(key)
                finished += 1
            return finished
        for key in [k for k, link in self.pending.items() if link['program'] and self._link_done(link)]:
            self._finish(key)
            finished += 1
        issued = False
        for link in self.pending.values():
            if not link['program']:
                if issued and time.perf_counter() >= deadline:
                    break
                self._issue(link)
                issued = True
        return finished

    def _waiting(self, key, wait):
        """For a program not linked yet: True when the caller should get None (pending, ``wait`` False). A failed link
        raises its error again; a pending one is finished now when ``wait``. Without ``wait`` a pending link stays pending
        even when the driver is done: only poll_links finishes it, so a frame never sees a program become ready part-way."""
        if key in self.failed:
            raise self.failed[key]
        if key in self.pending:
            if not wait:
                return True
            self._finish(key)
            if key in self.failed:
                raise self.failed[key]
        return False

    def _load_binary(self, path):
        """A program from a stored binary, or 0 when it is absent or the driver rejects it."""
        stored = read_program_binary(path)
        if not stored:
            return 0
        program = self.glCreateProgram()
        try:
            self.binary["glProgramBinary"](program, stored[0], stored[1], len(stored[1]))
            ok = ctypes.c_int(0)
            self.glGetProgramiv(program, 0x8B82, ctypes.byref(ok))   # LINK_STATUS
            if ok.value:
                return program
        except Exception:
            pass
        self.glDeleteProgram(program)
        return 0

    def _save_binary(self, path, program):
        try:
            size = ctypes.c_int(0)
            self.glGetProgramiv(program, 0x8741, ctypes.byref(size))   # GL_PROGRAM_BINARY_LENGTH
            if size.value <= 0:
                return
            blob, written, binary_format = ctypes.create_string_buffer(size.value), ctypes.c_int(0), ctypes.c_uint(0)
            self.binary["glGetProgramBinary"](program, size.value, ctypes.byref(written), ctypes.byref(binary_format), blob)
            if 0 < written.value <= size.value:
                write_program_binary(path, binary_format.value, blob.raw[:written.value])
        except Exception:
            pass

    def _link_source(self, vertex_source, fragment_source, attributes, retrievable=False):
        vertex = self._compile(0x8B31, vertex_source)
        fragment = self._compile(0x8B30, fragment_source)
        program = self.glCreateProgram()
        self.glAttachShader(program, vertex); self.glAttachShader(program, fragment)
        for name, location in attributes.items():
            self.glBindAttribLocation(program, location, name.encode())
        if retrievable:
            self.binary["glProgramParameteri"](program, 0x8257, 1)   # GL_PROGRAM_BINARY_RETRIEVABLE_HINT
        self.glLinkProgram(program)
        self.glDeleteShader(vertex); self.glDeleteShader(fragment)
        ok = ctypes.c_int(0)
        self.glGetProgramiv(program, 0x8B82, ctypes.byref(ok))   # LINK_STATUS
        if not ok.value:
            log = ctypes.create_string_buffer(4096)
            self.glGetProgramInfoLog(program, 4096, None, log)
            raise ShaderError(log.value.decode(errors="replace"))
        return program

    def program(self, joints=1):
        """The linked program; bones come from a texture, so one program fits every rig."""
        if joints > MAX_JOINTS:
            raise ShaderError(f"{joints} joints exceed the {MAX_JOINTS}-joint preview limit")
        size = MAX_JOINTS
        if size not in self.programs:
            self.programs[size] = (*self._link(VERTEX, FRAGMENT, dict(ATTRIBUTES, aRockAlpha=ROCK_ALPHA_ATTRIBUTE, aGroundBlend=GROUND_BLEND_ATTRIBUTE, aStaticPackedVector=STATIC_VECTOR_ATTRIBUTE, aTangent=TANGENT_ATTRIBUTE, aUV1=UV1_ATTRIBUTE), OPAQUE_UNIFORMS), size)
        return self.programs[size]

    def native_program_key(self, translation, srgb, instanced=False, scene=False, experimental=False, rule_preview=False, alpha_api=None,
                           alpha_discard=0.0, alpha_opacity=1.0):
        """The ``programs`` key native_program links under; present once that program is linked."""
        from nwo.viewer.native_glsl import EMITTER_VERSION
        pane = (alpha_api, float(alpha_discard), float(alpha_opacity)) if alpha_api is not None else None
        return ('native', EMITTER_VERSION, instanced, scene, experimental, rule_preview, pane, translation['translation_sha256'],
                tuple(sorted(srgb.items())), FRAGMENT, self._native_vertex(translation, instanced))

    @staticmethod
    def _native_vertex(translation, instanced):
        """The vertex program of a native translation: Rift Apart receipts (model viewer) read their vertex colour."""
        if translation.get('kind') == 'rcra' and not instanced:
            from nwo.viewer.rcra_glsl import vertex_source
            return vertex_source()
        if translation.get('vertex_light') and not instanced:      # a Tools of Destruction tie
            from nwo.viewer.luna_tod import vertex_source
            return vertex_source()
        return INSTANCED_VERTEX if instanced else VERTEX

    def native_program(self, translation, srgb, instanced=False, scene=False, experimental=False, rule_preview=False, alpha_api=None,
                       alpha_discard=0.0, alpha_opacity=1.0, wait=True):
        """(program, uniform locations) of a translated material; with ``wait`` False, None while its link is pending."""
        from nwo.viewer.native_glsl import fragment_source
        vertex = self._native_vertex(translation, instanced)
        key = self.native_program_key(translation, srgb, instanced, scene, experimental, rule_preview, alpha_api, alpha_discard, alpha_opacity)
        if key in self.programs:
            return self.programs[key]
        if self._waiting(key, wait):
            return None
        if key not in self.programs:
            extra = {}
            if translation.get('kind') == 'rcra':   # a Rift Apart receipt (nwo.viewer.rcra_glsl)
                from nwo.viewer import rcra_glsl
                surface = rcra_glsl.fragment_source(translation)
                names = (*OPAQUE_UNIFORMS, *surface['samplers'], rcra_glsl.PASS_UNIFORM, *rcra_glsl.SCENE_UNIFORMS,
                         *rcra_glsl.AMBIENT_UNIFORMS)
                extra = {} if instanced else {'aRcraColour': RCRA_COLOUR_ATTRIBUTE, 'aRcraBillboard': RCRA_BILLBOARD_ATTRIBUTE}
            elif translation.get('kind') == 'luna':   # a PS3 material's own program (nwo.viewer.luna_glsl)
                from nwo.viewer import luna_glsl, rcra_glsl
                surface = luna_glsl.fragment_source(translation)
                names = (*OPAQUE_UNIFORMS, *surface['samplers'], rcra_glsl.PASS_UNIFORM, *rcra_glsl.SCENE_UNIFORMS)
                extra = {'aRcraColour': RCRA_COLOUR_ATTRIBUTE} if translation.get('vertex_light') and not instanced else {}
            else:
                surface = fragment_source(translation, srgb, experimental=experimental, rule_preview=rule_preview,
                                          alpha_api=alpha_api, alpha_discard=alpha_discard, alpha_opacity=alpha_opacity)
                names = (*OPAQUE_UNIFORMS, *(s['uniform'] for s in surface['samplers']))
            attributes = INSTANCE_ATTRIBUTES if instanced else dict(ATTRIBUTES, aRockAlpha=ROCK_ALPHA_ATTRIBUTE, aGroundBlend=GROUND_BLEND_ATTRIBUTE, aStaticPackedVector=STATIC_VECTOR_ATTRIBUTE, aTangent=TANGENT_ATTRIBUTE, aUV1=UV1_ATTRIBUTE, **extra)
            source=surface['source'].replace('#version 120', '#version 120\n#define RC_SCENE_EFFECTS 1',1) if scene else surface['source']
            linked = self._link(vertex, source, attributes, names, key, wait)
            if linked is None:
                return None
            self.programs[key] = linked
        return self.programs[key]

    def fur_shell_program(self, receipt, srgb, wait=True):
        """A Rift Apart fur material's shell program (rcra_glsl.shell_vertex_source and its SHELL_BLEND receipt); with
        ``wait`` False, None while its link is pending."""
        from nwo.viewer import rcra_glsl
        vertex = rcra_glsl.shell_vertex_source()
        key = ('fur_shell', rcra_glsl.EMITTER_VERSION, receipt['translation_sha256'], tuple(sorted(srgb.items())), FRAGMENT,
               vertex)
        if key in self.programs:
            return self.programs[key]
        if self._waiting(key, wait):
            return None
        if key not in self.programs:
            surface = rcra_glsl.fragment_source(receipt)
            names = (*OPAQUE_UNIFORMS, *surface['samplers'], rcra_glsl.PASS_UNIFORM, *rcra_glsl.SCENE_UNIFORMS,
                     *rcra_glsl.SHELL_UNIFORMS, *rcra_glsl.AMBIENT_UNIFORMS)
            attributes = dict(ATTRIBUTES, aRockAlpha=ROCK_ALPHA_ATTRIBUTE, aGroundBlend=GROUND_BLEND_ATTRIBUTE,
                              aStaticPackedVector=STATIC_VECTOR_ATTRIBUTE, aTangent=TANGENT_ATTRIBUTE, aUV1=UV1_ATTRIBUTE,
                              aRcraColour=RCRA_COLOUR_ATTRIBUTE, aRcraBillboard=RCRA_BILLBOARD_ATTRIBUTE)
            linked = self._link(vertex, surface['source'], attributes, names, key, wait)
            if linked is None:
                return None
            self.programs[key] = linked
        return self.programs[key]

    def glass_program(self):
        """The forward (glass) program: same vertex shader and attributes, GLASS_FRAGMENT."""
        if "glass" not in self.programs:
            attributes = dict(ATTRIBUTES, aRockAlpha=ROCK_ALPHA_ATTRIBUTE,
                              aGroundBlend=GROUND_BLEND_ATTRIBUTE,
                              aStaticPackedVector=STATIC_VECTOR_ATTRIBUTE, aTangent=TANGENT_ATTRIBUTE, aUV1=UV1_ATTRIBUTE)
            self.programs["glass"] = self._link(VERTEX, GLASS_FRAGMENT, attributes, GLASS_UNIFORMS)
        return self.programs["glass"]

    def instanced_program(self, glass=False, scene=False):
        """Level viewer: INSTANCED_VERTEX with the opaque or the glass fragment shader."""
        key = "instanced_glass" if glass else ("instanced_scene" if scene else "instanced")
        if key not in self.programs:
            fragment=GLASS_FRAGMENT if glass else FRAGMENT
            if scene and not glass:fragment=fragment.replace("#version 120","#version 120\n#define RC_SCENE_EFFECTS 1",1)
            if glass:fragment=fragment.replace("#version 120","#version 120\n#define RC_SCENE_SHADOW 1",1)   # sun cascades for the window glass
            self.programs[key] = self._link(INSTANCED_VERTEX, fragment,
                                            INSTANCE_ATTRIBUTES, GLASS_UNIFORMS if glass else OPAQUE_UNIFORMS)
        return self.programs[key]

    def sky_program(self):
        """Level viewer sky: clear-sky profile and the Rk_Sky_Dome cloud port (SKY_FRAGMENT)."""
        if "sky" not in self.programs:
            self.programs["sky"] = self._link(SKY_VERTEX, SKY_FRAGMENT, {}, SKY_UNIFORMS)
        return self.programs["sky"]

    def beam_program(self):
        """Level viewer light-cone beams: the port of the game's cone pixel program (BEAM_FRAGMENT)."""
        if "beam" not in self.programs:
            self.programs["beam"] = self._link(BEAM_VERTEX, BEAM_FRAGMENT, {}, BEAM_UNIFORMS)
        return self.programs["beam"]

    def effect_program(self):
        """Model-viewer idle-effect sprites (EFFECT_FRAGMENT, nwo/viewer/idle_effect.py)."""
        if "effect" not in self.programs:
            self.programs["effect"] = self._link(EFFECT_VERTEX, EFFECT_FRAGMENT, {}, EFFECT_UNIFORMS)
        return self.programs["effect"]

    def hdr_resolve_program(self):
        """Model viewer: tonemap of the float scene target (HDR_RESOLVE_FRAGMENT)."""
        if "hdr_resolve" not in self.programs:
            self.programs["hdr_resolve"] = self._link(HDR_RESOLVE_VERTEX, HDR_RESOLVE_FRAGMENT, {}, HDR_RESOLVE_UNIFORMS)
        return self.programs["hdr_resolve"]

    def bloom_program(self, kind):
        """Model viewer bloom passes (nwo/viewer/bloom.py PROGRAMS): down13, prefilter, down or up; Rift Apart's
        (nwo/games/rcra/bloom.py PROGRAMS): rcra_half, rcra_down or rcra_up."""
        key = "bloom_" + kind
        if key not in self.programs:
            if kind.startswith("rcra_"):
                from nwo.games.rcra import bloom
            else:
                from nwo.viewer import bloom
            fragment, uniforms = bloom.PROGRAMS[kind]
            self.programs[key] = self._link(bloom.VERTEX, fragment, {}, uniforms)
        return self.programs[key]

    def scorch_program(self):
        """Level viewer scorch-mark decals (SCORCH_FRAGMENT)."""
        if "scorch" not in self.programs:
            self.programs["scorch"] = self._link(SCORCH_VERTEX, SCORCH_FRAGMENT, {}, SCORCH_UNIFORMS)
        return self.programs["scorch"]

    def pick_program(self):
        """Level viewer click-to-identify: INSTANCED_VERTEX writing a flat id colour (uPickColour)."""
        if "pick" not in self.programs:
            self.programs["pick"] = self._link(INSTANCED_VERTEX, PICK_FRAGMENT, INSTANCE_ATTRIBUTES, ("uPickColour", "uTexC", "uPickCut"))
        return self.programs["pick"]
