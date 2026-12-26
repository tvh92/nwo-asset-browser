"""How a model is dressed before it is shown or exported: the paint of its palette materials, the models attached
to it, and the object it is a part of in a level.

A ``ModelSetup`` is part of a loaded model's identity (``SourcePreviewLoader``), so the 3D view, its clips and the exports
of one setup agree. ``Game.dress`` applies it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Prop:
    """A model held at an attach point (a locator or joint) of another one."""
    path: str                    # archive path of the attached model
    point: str                   # locator or joint name
    look: int = 0
    clip: str = ''               # label of one of its own clips that poses it ('': its rest pose)
    frame: int = 0               # the frame of that clip
    offset: tuple = (0.0, 0.0, 0.0)     # in the attach point's frame, game units
    rotation: tuple = (0.0, 0.0, 0.0)   # degrees about the attach point's x, then y, then z axis
    scale: float = 1.0

    @property
    def name(self) -> str:
        return Path(self.path).stem

    def text(self) -> str:
        return f'{self.name} on {self.point}' + (f' ({self.clip}, frame {self.frame})' if self.clip else '')


@dataclass(frozen=True)
class Assembly:
    """An object a level builds from many models (a ship of hull pieces), shown and exported as one model."""
    zone: str                    # archive path of the level zone that places it
    group: int                   # id its parts share there
    parts: int = 0               # how many the zone lists, for labels

    @property
    def name(self) -> str:
        return f'{Path(self.zone).stem}_{self.group:016x}'[:-8]

    def text(self) -> str:
        return f'{self.parts} parts in {Path(self.zone).stem}'


@dataclass(frozen=True)
class ModelSetup:
    paint: int | None = None     # the ColorID every palette material takes (None: each material's own)
    props: tuple = ()
    assembly: Assembly | None = None   # the whole object in place of the model alone

    def __bool__(self) -> bool:
        return self.paint is not None or bool(self.props) or self.assembly is not None

    def suffix(self) -> str:
        """What the setup adds to an export's name: 'paint4_with_blizar_tablet'."""
        parts = [] if self.paint is None else [f'paint{self.paint}']
        if self.assembly is not None:
            parts.append('in_' + self.assembly.name)
        if self.props:
            parts.append('with_' + '_'.join(dict.fromkeys(prop.name for prop in self.props)))
        return '_'.join(parts)


__all__ = ['Assembly', 'ModelSetup', 'Prop']
