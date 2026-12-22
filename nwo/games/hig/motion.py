"""What moves in a level of the High Impact Games titles: the clip each object starts with, sliding textures and the sea.

Two kinds of rule stand here, and a level's actors say which one chose their clip:

* **Decoded.** The engine sets every object to clip 0 at time 0; its class's code then plays another. ``SIZE_MATTERS`` is what
  each class had settled on after running the PS2 level modules (``LVL/LEVEL_xx.REL``: LEVEL_01 to 10 and 22 to 24) for six
  seconds with nobody near, by class and the state the gameplay file gives the object. The PSP version's modules hold the
  same classes. ``SECRET_AGENT`` is the clip a class's start code names in Secret Agent Clank's modules (``LEVEL_xx.PRX``),
  read without running them.
* **The reader's choice** for every other class (``choose``), and for an object its code keeps hidden until it is needed: the
  first clip named after idling, else clip 0 when it loops, else the bind pose.

A texture's sliding speed is in the model's material row. The sea is what ``WaterWaves`` draws (LEVEL_01.REL, 0x1C6690).
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.hig import anim, gde
from nwo.games.hig.wad import signature
from nwo.levels import level_motion

DECODED, CHOICE = 'as the game starts it', "the reader's choice"
FIRST = 0          # clip 0, whatever its name
HIDDEN = None      # the class's code hides the object: the reader's rule
# {class: clip, or {state: clip} with -1 for any other state}. Names are cut at 8 characters, as the files cut them.
SIZE_MATTERS = {
    **dict.fromkeys(('BlasterClone', 'BotFlinger', 'BuryBlossom', 'BustyNurse', 'ClankElectroTorso', 'ClankRamTorso', 'ClankSawTorso',
                     'ClankSpikeTorso', 'EnemyElectroTorso', 'EnemyRamTorso', 'EnemySawTorso', 'Drone01', 'ElectroSoldier02',
                     'EliteCloneMuscle', 'EliteCloneSpeedy', 'Lvl06MedicTurret', 'MedicBot', 'Mungo', 'MungoDrone', 'Otto', 'OttoChase',
                     'PygmyB', 'QuarkDoctor', 'RatchetShip', 'SmasherBot', 'StoneIdol', 'TMRobotHead', 'TMRobotHeadB', 'TMRobotHeadC',
                     'TreehouseEliteCloneMuscle'), 'IDLE'),
    **dict.fromkeys(('BasicAnimated', 'Lvl05UFO', 'GiantClankPlayer'), FIRST),
    **dict.fromkeys(('SproutomaticPickup', 'Teleporter', 'TrainingDummy', 'FloatingCamera', 'Level08Cutscene01'), 'Idle'),
    **dict.fromkeys(('ClankBotFlingerVehicle', 'EnemyBotFlingerVehicle'), 'FIRE_LOO'),
    'Birdadactyl': 'ANIM_FLY', 'BouncySprout': 'Grow', 'ClankBot': 'IDLE1', 'ClankPlr': 'IDLE_DEF', 'Crab': {2: HIDDEN, -1: 'IDLE'},
    'DropshipB': 'FLY', 'DropshipC': 'FLY', 'ElectroSoldier01': {0: 'IDLE', 1: 'WALK', 2: 'ALRT'}, 'FactoryInspector': 'DEATH',
    'FactoryWorker': 'IDLE1', 'FarmerBot': {2: 'IDLE_1', 8: 'BALE_HAY'}, 'FarmerVehicle': 'IDLE_1',
    'FlyingHypo': {3: 'ALERT', -1: 'IDLE'}, 'HappyRam': 'IDLE1', 'HappyRamVehicle': 'Charge', 'HeavyTorso01': {4: 'MOUNT', -1: 'IDLE'},
    'Level08Cutscene02': 'ShipIdle', 'LunaBoss': 'PlaneIdl', 'LunaBossPilot': 'ShipIdle', 'LunaCutscene': 'RUN', 'LunaLever': 'Pull',
    'LunaNPC': 'IDLE_BRE', 'Lvl05Umbrella': 'OPEN', 'ModVendor': 'CLOSE', 'MonsterRam': HIDDEN, 'NanoBot': {0: 'WALK', 2: 'IDLE'},
    'ObstacleSaw': 'RETRACTE', 'OttoGiant': 'JPACKIDL', 'PathAnimal': 'Fly', 'Pygmy': HIDDEN, 'RatchetCloneBlaster': {21: 'StrafeL', -1: HIDDEN},
    'RatchetCloneWrench': {25: 'Idle', -1: HIDDEN}, 'Razorback': 'TREE_IDL', 'RiotCar': 'MOVING', 'SentryTurret01': 'ALERT',
    'Sharkagator': HIDDEN, 'ShockSoldier01': {0: 'IDLE', 1: 'WALK', 2: 'RUN', 3: 'ATK'},
    'ShockSoldier02': {0: 'IDLE', 1: 'WALK', 2: 'CAR', 3: 'IDLE', 5: 'IDLE'}, 'Skyboard': 'GRAB', 'Skyboarder01': {2: 'IDLE_NO_', -1: 'IDLE'},
    'Sprout': 'GROUND', 'SurvivalTrapeze': 'SWING', 'TMRobotTorsoA': {4: 'INACTIVE', 5: 'INACTIVE', 8: 'INACTIVE', -1: 'AIM'},
    'TMRobotTorsoB': 'AIM', 'TMRobotTorsoCutscene': 'RUN', 'TrainingBot': {0: 'IDLEBREA', 5: HIDDEN}, 'TreehouseDozer': 'ATTACK',
    'WrenchClone': 'ANIM_IDL', 'Vendor': 'CLOSE',
}
SECRET_AGENT = {
    'BeeDog': 'IDLE', 'Countess': 'TEMP', 'DanceGuest': 'CLAP', 'GBMidge': 'STATIC_S', 'GadgetBotSwing': FIRST, 'HellaCarrier': 'IDLE',
    'KudzuEye': 'CLOSEIDL', 'KudzuTentacle': 'IDLE1', 'Lvl01GuardProp': 'IDLE', 'Nefarious': 'Idle', 'PhoneBooth': 'Close', 'RatchetShip': 'Still',
    'Sharkaangler': 'UNDERWAT', 'Sharkaplatform': 'UNDERWAT', 'Spore': FIRST, 'TitaniumBolt': 'Idle', 'TreehouseBoltBoss': 'INTRO',
    'ZillaBot': 'INTRO',
}
# Classes whose code starts that clip at a random moment. Which moment is the reader's: a spread by the object's number.
SPREAD = {signature(name) for name in (
    'BuryBlossom', 'BasicAnimated', 'ClankBotFlingerVehicle', 'ClankElectroTorso', 'ClankRamTorso', 'ClankSawTorso', 'ClankSpikeTorso',
    'DanceGuest', 'EnemyBotFlingerVehicle', 'EnemyElectroTorso', 'EnemyRamTorso', 'EnemySawTorso', 'FarmerBot', 'FarmerVehicle',
    'HappyRam', 'HappyRamVehicle', 'KudzuTentacle', 'Level08Cutscene01', 'Lvl01GuardProp', 'Nefarious', 'PathAnimal', 'PygmyB',
    'QuarkDoctor', 'RatchetShip', 'Razorback', 'Sharkaangler', 'Sharkaplatform', 'StoneIdol', 'TitaniumBolt', 'TrainingDummy')}
GOLDEN = 0.618034
SPEEDS = {signature('PathAnimal'): 2.0}   # the middle of the 1.8 to 2.3 its code picks from
_TABLES = {agent: {signature(name): clip for name, clip in table.items()} for agent, table in ((False, SIZE_MATTERS), (True, SECRET_AGENT))}


def choose(clips):
    """The number of the clip the reader picks for an object whose own is not known, or None for the bind pose."""
    held = [i for i, clip in enumerate(clips) if clip.present]
    for prefix in ('IDLE', 'ANIM_IDL', 'STILL'):
        for looped in (True, False):
            for i in held:
                if clips[i].name.upper().startswith(prefix) and clips[i].loops == looped:
                    return i
    return next((i for i in held if 'IDL' in clips[i].name.upper()), 0 if 0 in held and clips[0].loops else None)


def known(moby, agent):
    """The decoded clip of a placed object, by name or ``FIRST``; HIDDEN without one. ``agent``: Secret Agent Clank."""
    clip = _TABLES[agent].get(moby.kind, HIDDEN)
    return clip.get(moby.state, clip.get(-1, HIDDEN)) if isinstance(clip, dict) else clip


def start_clip(moby, clips, agent):
    """(clip number or None, DECODED or CHOICE) of a placed object."""
    clip = known(moby, agent)
    if clip is not HIDDEN:
        for i, row in enumerate(clips):
            if row.present and (i == clip or row.name == clip):
                return i, DECODED
    return choose(clips), CHOICE


def spread(moby):
    """How far into its clip an object starts, 0 to 1."""
    return moby.number * GOLDEN % 1.0 if moby.kind in SPREAD else 0.0


def palette(data, clip, rest, skeleton):
    """(F, J, 3, 4) matrices that carry a model's bind pose through a clip; a clip that does not loop stays at its end, where
    the game leaves it."""
    rotations, translations, scales = (part if clip.loops else part[-1:] for part in anim.pose(data, clip, *rest))
    found = anim.worlds(rotations, translations, scales, [joint['parent'] for joint in skeleton['joints']]) @ skeleton['inverse_binds']
    if not np.isfinite(found).all():
        raise ValueError(f'{clip.name} is not finite')
    return found[:, :, :3]


# -- textures ----------------------------------------------------------------------------------------------------

SPEED = 0x9C   # in a material row: how far the first texture slides along u and v in a second, in repeats


def scrolls(data):
    """{material number: (u, v)} of a model's sliding textures. One the game makes a reflection takes its place from the view."""
    head, found = gde.header(data), {}
    table, = struct.unpack_from('<I', data, 12)
    for slot, material in enumerate(head['materials']):
        speed = struct.unpack_from('<2f', data, table + gde.MATERIAL * slot + SPEED)
        if any(speed) and all(map(math.isfinite, speed)) and not material['flags'] & gde.REFLECTION:
            found[slot] = speed
    return found


def slide(speed):
    """The texture's offset as a function of the clock."""
    return lambda seconds: (seconds * speed[0] % 1.0, seconds * speed[1] % 1.0)


# -- the sea -----------------------------------------------------------------------------------------------------

SEA = signature('WaterWaves')
TILE_SCALE = 0.7
TILE = 100 * TILE_SCALE              # metres
OVERLAP = 1e-4                       # added to the tiles' scale
SEA_COLOUR = (128, 128, 128, 64)     # one flat light: half see-through
SWELL = 0.5
AROUND = 3                           # tiles the game draws on either side of the camera


def sea_offset(seconds):
    """How far the sea's texture has slid."""
    return ((seconds / 170 + math.cos(seconds / 400)) % 1.0, (seconds / 220 + math.sin(seconds / 450)) % 1.0)


def sea_tiles(height, low, high):
    """The matrices of the sea's tiles, whose places are multiples of ``TILE``. The game draws the six by six around the
    camera, the outer ones coarser and half a metre lower. The reader draws every tile a camera inside ``low`` to ``high``
    (the level's corners) would bring up, all of them fine and level, so that the sea is whole from outside too."""
    first, last = (np.floor(np.array([p[0], p[2]]) / TILE + 0.5).astype(int) for p in (low, high))
    rows = []
    for x in range(first[0] - AROUND, last[0] + AROUND):
        for z in range(first[1] - AROUND, last[1] + AROUND):
            row = np.diag([TILE_SCALE + OVERLAP, 1.0, TILE_SCALE + OVERLAP, 1.0])
            row[3, :3] = x * TILE, height, z * TILE
            rows.append(row)
    return rows


def sea_swell(gameplay, moby):
    """(matrices (F, 3, 4) of one swell, frames a second) of the sea: its height goes up and down as one."""
    height, rate = struct.unpack_from('<2f', gameplay.data, moby.data)
    if not rate > 0:
        return np.diag([1.0, height, 1.0])[None] @ np.eye(3, 4), 1.0
    return level_motion.cycle(lambda t: np.diag([1.0, height * (1 + SWELL * math.sin(rate * t)), 1.0]) @ np.eye(3, 4), 2 * math.pi / rate)
