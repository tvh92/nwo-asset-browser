"""A small Emotion Engine that runs a PS2 level's own code: the R5900's integer, FPU and multimedia instructions, VU0's in
macro mode and VU0's programs, translated to Python source a basic block at a time.

Written from the public instruction set descriptions; no emulator's code is used. Floats are Python floats, a little more
exact than the console's, except that a bit pattern the console reads as a huge number (exponent 255) is that number here,
so any 32 bits survive a trip through a float register. Integer registers are signed 64-bit Python ints, their upper halves
apart. There is no timing, no interrupt and no device: a device register keeps what was written, a memory transfer is done at
once, and what the host sends elsewhere it hears through ``sent``. The host replaces a function of the program with ``hook``,
and names a range of library functions that do nothing here in ``ignored``.
"""
from __future__ import annotations

import math
from operator import itemgetter
import struct

RAM, SPR, IO = 0x2000000, 0x4000, 0x20000
RETURN = 0xFFFFFFFC   # where a function called by the host returns to
VU0 = RAM + SPR + 0x10000
S32, M32, M64, B63 = 0x80000000, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 1 << 63
MACRO = -2               # the key of macro mode's MAC flags in ``EE.mac``
HUGE = float((1 << 24) - 1 << 105)   # the console's largest number, 0x7FFFFFFF
_f, _I = struct.Struct('<f'), struct.Struct('<I')


def to_float(bits):
    bits &= M32
    if bits & 0x7F800000 == 0x7F800000:
        value = (0x800000 | bits & 0x7FFFFF) * 2.0 ** 105
        return -value if bits & S32 else value
    return _f.unpack(_I.pack(bits))[0]


def to_bits(value):
    if -3.4028234e38 < value < 3.4028234e38:
        return _I.unpack(_f.pack(value))[0]
    if value != value:
        return 0x7FFFFFFF
    size = min(int(min(abs(value), HUGE)) >> 104, (1 << 25) - 1)   # 25 bits: exponent 254 or 255
    bits = 0x7F800000 | (size >> 1 & 0x7FFFFF) if size >> 24 else 0x7F000000 | (size & 0x7FFFFF)
    return bits | (S32 if value < 0 else 0)


def signed(value, size=32):
    value &= (1 << size) - 1
    return value - (1 << size) if value >> size - 1 else value


def to_int(value, scale=1.0):
    value *= scale
    return -S32 if value <= -2147483648.0 else 0x7FFFFFFF if value >= 2147483647.0 else int(value)


def divide(a, b):
    if b == 0 or -1.1754943e-38 < b < 1.1754943e-38:
        return -HUGE if (math.copysign(1, a) < 0) != (math.copysign(1, b) < 0) else HUGE
    return max(-HUGE, min(HUGE, a / b))


def computes(word):
    """Whether a vector instruction's upper half sets the MAC flags."""
    fn, code = word & 63, (word >> 6 & 31) << 2 | word & 3
    return fn < 48 or fn >= 60 and code < 0x2F and not 0x10 <= code < 0x18 and code not in (0x1D, 0x1F)


class Stop(Exception):
    """The program did something the host cannot follow; the message says where."""


class EE:
    def __init__(self):
        self.ram = bytearray(RAM + SPR + IO)
        view = memoryview(self.ram)
        self.mb, self.msb, self.mh, self.msh = view, view.cast('b'), view.cast('H'), view.cast('h')
        self.mi, self.mw, self.mq, self.mf = view.cast('i'), view.cast('I'), view.cast('q'), view.cast('f')
        self.r, self.h, self.f, self.v = [0] * 36, [0] * 36, [0.0] * 33, [0.0] * 136   # r: 32 hi, 33 lo, 34 hi1, 35 lo1
        self.v[3] = 1.0
        self.vi, self.q, self.i, self.flag, self.sa = [0] * 32, 0.0, 0.0, 0, 0
        self.blocks, self.hooks, self.steps, self.limit = {}, {}, 0, 0
        self.flagged, self.mac = None, {}
        self.sent, self.programs, self.ignored, self.pc = None, {}, (0, 0), 0
        self.scope = dict(E=self, r=self.r, h=self.h, f=self.f, V=self.v, mb=self.mb, msb=self.msb, mh=self.mh, msh=self.msh,
                          mi=self.mi, mw=self.mw, mq=self.mq, mf=self.mf, X=self.device, tf=to_float, tb=to_bits, sg=signed,
                          ti=to_int, dv=divide, sq=math.sqrt, HUGE=HUGE)

    # -- memory ----------------------------------------------------------------------------------------------

    @staticmethod
    def device(at):
        """The place in ``ram`` of an address past the main memory: the scratchpad, a mirror, or a page nothing reads."""
        if at >> 28 == 7:
            return RAM + (at & SPR - 1)
        if at >> 16 == 0x1000:
            return RAM + SPR + (at & 0xFFFF)
        if at >> 16 == 0x1100:   # VU0's program and data
            return VU0 + (at & 0x7FFF)
        if 2 <= at >> 28 <= 3 or at >> 28 >= 8:
            low = at & 0x1FFFFFFF
            return low if low < RAM else RAM + SPR + 0x18000 + (at & 0x7FF0)
        return RAM + SPR + (0x18000 | at & 0x7FFF)

    def load_segments(self, data):
        """Copy a level program's segments {address, size, kind, entry, bytes}; the last entry."""
        at, entry = 0, 0
        while at + 16 <= len(data):
            where, size, _kind, start = struct.unpack_from('<4I', data, at)
            if not size or at + 16 + size > len(data) or not 0x100000 <= where < RAM:
                break
            self.ram[where:where + size] = data[at + 16:at + 16 + size]
            entry, at = start, at + 16 + size
        return entry

    def load_elf(self, data):
        entry, at = struct.unpack_from('<2I', data, 0x18)
        size, count = struct.unpack_from('<2H', data, 0x2A)
        for i in range(count):
            kind, offset, where, _p, held, whole = struct.unpack_from('<6I', data, at + i * size)
            if kind == 1:
                self.ram[where:where + whole] = data[offset:offset + held] + bytes(whole - held)
        return entry

    def u32(self, at):
        return self.mw[at >> 2]

    def wrote(self, at):
        """A device register was written: a transfer is done at once."""
        if at & 0xFF or not 0x8000 <= at < 0xE000 or not self.mw[RAM + SPR + at >> 2] & 0x100:
            return
        base = RAM + SPR + at >> 2
        self.mw[base] &= ~0x100
        if at in (0xD000, 0xD400):
            madr, size, spr = self.mw[base + 4] & 0x1FFFFF0, self.mw[base + 8] * 16, RAM + (self.mw[base + 32] & 0x3FF0)
            if at == 0xD400 and self.mw[base] >> 2 & 3 == 1:
                data = self.chain(base)[:RAM + SPR - spr]
                self.ram[spr:spr + len(data)] = data
                self.mw[base + 8] = 0
                return
            source, target = (spr, madr) if at == 0xD000 else (madr, spr)
            self.ram[target:target + size] = self.ram[source:source + size]
            self.mw[base + 8], self.mw[base + 4] = 0, madr + size
        elif at == 0x8000:
            self.vif0(base)
        elif self.sent is not None:
            self.sent(at, base)

    def chain(self, base):
        """The quadwords a source chain or a plain transfer of a channel sends, tags left out (their upper half kept with TTE)."""
        mode, tte = self.mw[base] >> 2 & 3, self.mw[base] >> 6 & 1
        madr, count, tadr = self.mw[base + 4], self.mw[base + 8], self.mw[base + 12]
        ram, out, stack = self.ram, [], []
        place = self.device
        if mode == 0 or count:
            at = place(madr) if madr >= RAM else madr
            out.append(ram[at:at + count * 16])
        while mode == 1 and len(out) < 200000:
            at = place(tadr) if tadr >= RAM else tadr & ~15
            word, where = self.mw[at >> 2], self.mw[at + 4 >> 2]
            count, kind = word & 0xFFFF, word >> 28 & 7
            if tte:
                out.append(ram[at + 8:at + 16])
            source, tadr = (tadr + 16, tadr + 16 + count * 16) if kind in (1, 2, 5, 6, 7) else (where, tadr + 16)
            if kind == 2:
                tadr = where
            elif kind == 5:
                stack.append(source + count * 16)
                tadr = where
            elif kind == 6 and stack:
                tadr = stack.pop()
                kind = 1
            if where >> 31 and kind in (0, 3, 4):   # the scratchpad bit
                source = 0x70000000 | where & 0x3FF0
            start = place(source) if source >= RAM else source
            out.append(ram[start:start + count * 16])
            if kind in (0, 6, 7) or word >> 31 and self.mw[base] >> 7 & 1:
                break
        return b''.join(bytes(x) for x in out)

    def vif0(self, base):
        data, at = self.chain(base), 0
        while at + 4 <= len(data):
            word = _I.unpack_from(data, at)[0]
            command, count = word >> 24 & 0x7F, word >> 16 & 0xFF
            at += 4
            if command == 0x4A:   # MPG
                size, where = (count or 256) * 8, VU0 + (word & 0x1FF) * 8
                self.ram[where:where + size] = data[at:at + size]
                self.programs.clear()
                at += size
            elif command >= 0x60:
                size = ((32 >> (command & 3)) * ((command >> 2 & 3) + 1) * (count or 256) + 31) // 32 * 4
                if command == 0x6C:
                    where = VU0 + 0x4000 + (word & 0xFF) * 16
                    self.ram[where:where + size] = data[at:at + size]
                at += size
            elif command == 0x20:
                at += 4
            elif command in (0x30, 0x31):
                at += 16

    # -- running ---------------------------------------------------------------------------------------------

    def run(self, pc, steps=50_000_000):
        """Run from ``pc`` until the code returns to RETURN, for at most ``steps`` instructions."""
        blocks, limit = self.blocks, self.steps + steps
        while pc != RETURN:
            block = blocks.get(pc)
            if block is None:
                block = blocks[pc] = self.compile(pc)
            self.pc = pc
            pc = block()
            if self.steps > limit:
                raise Stop(f'no end after {steps} instructions, at {pc:x}')

    def call(self, at, *arguments, steps=50_000_000):
        """Call a function of the program with integer ``arguments``; its v0."""
        saved, stack = self.r[31], self.r[29]
        for i, value in enumerate(arguments):
            self.r[4 + i] = signed(value)
        self.r[31] = RETURN
        try:
            self.run(at, steps)
        finally:
            self.r[31], self.r[29] = saved, stack
        return self.r[2]

    def replaced(self, function):
        r = self.r

        def block():
            self.steps += 1
            value = function(self)
            if value is not None:
                r[2] = value
            return r[31] & M32
        return block

    def hook(self, at, function):
        """Run ``function(self)`` in place of the program's at ``at``; what it returns goes to v0 (None: left alone)."""
        self.blocks[at] = self.hooks[at] = self.replaced(function)

    # -- translation -----------------------------------------------------------------------------------------

    def compile(self, pc):
        if not 0x80000 <= pc < RAM:
            raise Stop(f'jump to {pc:x} from {self.pc:x} ra {self.r[31]:x}')
        if self.ignored[0] <= pc < self.ignored[1]:
            return self.replaced(lambda _ee: 0)
        lines, at, count, loop = [], pc, 0, False
        while True:
            word = self.mw[at >> 2]
            count += 1
            branch = self.branch(word, at)
            if branch is None:
                self.one(word, at, lines)
                at += 4
                if count >= 400 or at in self.hooks:
                    lines.append(f'return {at}')
                    break
                continue
            before, test, target, likely = branch
            slot = []
            self.one(self.mw[at + 4 >> 2], at + 4, slot)
            count += 1
            if test is None:
                lines += before + slot + [f'return {target}']
            else:
                loop = target == pc
                lines += before + [f'c={test}'] + ([] if likely else slot) + ['if c:'] + ['  ' + s for s in (slot if likely else [])]
                lines += ['  E.steps+=%d' % (count if loop else 0), '  continue' if loop else f'  return {target}', f'return {at + 8}']
            break
        if loop:
            head = ['n=0', 'while 1:', ' n+=1', ' if n>3000000: raise Stop("spin at %x")' % pc]
            lines = head + [' ' + s for s in lines]
        source = f'def b():\n E.steps+={count}\n' + '\n'.join(' ' + s for s in lines)
        scope = self.scope
        scope['Stop'] = Stop
        exec(compile(source, f'{pc:x}', 'exec'), scope)
        return scope['b']

    def branch(self, w, at):
        """(lines before, test or None, target, likely) of a branch or jump."""
        op, rs, rt, fn = w >> 26, w >> 21 & 31, w >> 16 & 31, w & 63
        there = at + 4 + signed(w, 16) * 4
        link = f'r[31]={at + 8}'
        if op in (2, 3):
            return [link] if op == 3 else [], None, (w & 0x3FFFFFF) << 2, False
        if op == 0 and fn in (8, 9):
            rd = w >> 11 & 31
            return [f't=r[{rs}]&{M32}'] + ([f'r[{rd}]={at + 8}'] if fn == 9 and rd else []), None, 't', False
        if op in (4, 5, 20, 21):
            sign = '==' if op in (4, 20) else '!='
            return [], None if rs == rt and sign == '==' else f'r[{rs}]{sign}r[{rt}]', there, op > 16
        if op in (6, 7, 22, 23):
            return [], f'r[{rs}]{"<=" if op in (6, 22) else ">"}0', there, op > 16
        if op == 1 and rt in (0, 1, 2, 3, 16, 17, 18, 19):
            return [link] if rt & 16 else [], f'r[{rs}]{">=" if rt & 1 else "<"}0', there, bool(rt & 2)
        if op == 17 and rs == 8:
            return [], 'E.flag' if rt & 1 else 'not E.flag', there, bool(rt & 2)
        if op == 18 and rs == 8:   # bc2: VU0 is never busy
            return [], '0' if rt & 1 else '1', there, bool(rt & 2)
        return None

    def one(self, w, at, out):
        op, rs, rt, rd, sh, fn = w >> 26, w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w >> 6 & 31, w & 63
        im, ui, e = signed(w, 16), w & 0xFFFF, out.append

        def s32(text, to):
            if to:
                e(f'r[{to}]=(({text})+{S32}&{M32})-{S32}')

        def s64(text, to):
            if to:
                e(f'r[{to}]=(({text})+{B63}&{M64})-{B63}')

        def plain(text, to):
            if to:
                e(f'r[{to}]={text}')

        def where():
            e(f'a=r[{rs}]+{im}&{M32}')
            e(f'if a>={RAM}: a=X(a)')
        if w == 0 or op in (47, 51) or (op == 0 and fn == 15):   # nop, cache, pref, sync
            return
        if op == 0:
            a, b = f'r[{rs}]', f'r[{rt}]'
            if fn == 0:
                s32(f'{b}<<{sh}', rd)
            elif fn == 2:
                s32(f'({b}&{M32})>>{sh}', rd)
            elif fn == 3:
                plain(f'sg({b})>>{sh}', rd)
            elif fn == 4:
                s32(f'{b}<<({a}&31)', rd)
            elif fn == 6:
                s32(f'({b}&{M32})>>({a}&31)', rd)
            elif fn == 7:
                plain(f'sg({b})>>({a}&31)', rd)
            elif fn in (10, 11):
                if rd:
                    e(f'if {b}{"==" if fn == 10 else "!="}0: r[{rd}]={a}')
            elif fn == 12:
                e(f'E.syscall({at})')
            elif fn == 13:
                e('pass')
            elif fn in (16, 18):
                plain('r[32]' if fn == 16 else 'r[33]', rd)
            elif fn in (17, 19):
                e(f'r[{32 if fn == 17 else 33}]={a}')
            elif fn in (24, 25, 26, 27):
                self.multiply(out, fn, rs, rt, rd, 32)
            elif fn in (32, 33):
                s32(f'{a}+{b}', rd)
            elif fn in (34, 35):
                s32(f'{a}-{b}', rd)
            elif fn in (36, 37, 38):
                plain(f'{a}{"&|^"[fn - 36]}{b}', rd)
            elif fn == 39:
                plain(f'~({a}|{b})', rd)
            elif fn == 40:
                plain('E.sa', rd)
            elif fn == 41:
                e(f'E.sa={a}')
            elif fn == 42:
                plain(f'1 if {a}<{b} else 0', rd)
            elif fn == 43:
                plain(f'1 if {a}&{M64}<{b}&{M64} else 0', rd)
            elif fn in (44, 45):
                s64(f'{a}+{b}', rd)
            elif fn in (46, 47):
                s64(f'{a}-{b}', rd)
            elif fn in (20, 56, 60):
                s64(f'{b}<<' + (f'({a}&63)' if fn == 20 else str(sh + (32 if fn == 60 else 0))), rd)
            elif fn in (22, 58, 62):
                s64(f'({b}&{M64})>>' + (f'({a}&63)' if fn == 22 else str(sh + (32 if fn == 62 else 0))), rd)
            elif fn in (23, 59, 63):
                plain(f'{b}>>' + (f'({a}&63)' if fn == 23 else str(sh + (32 if fn == 63 else 0))), rd)
            elif fn in (48, 49, 50, 51, 52, 54):
                e('pass')
            else:
                self.missing(out, w, at)
            return
        if op == 1:
            if rt in (24, 25):   # mtsab, mtsah
                e(f'E.sa=((r[{rs}]^{ui})&{15 if rt == 24 else 7})*{8 if rt == 24 else 16}')
            else:
                self.missing(out, w, at)
            return
        if op in (8, 9):
            s32(f'r[{rs}]+{im}', rt) if rs else plain(str(im), rt)
        elif op == 10:
            plain(f'1 if r[{rs}]<{im} else 0', rt)
        elif op == 11:
            plain(f'1 if r[{rs}]&{M64}<{im & M64} else 0', rt)
        elif op == 12:
            plain(f'r[{rs}]&{ui}', rt)
        elif op == 13:
            plain(f'r[{rs}]|{ui}', rt)
        elif op == 14:
            plain(f'r[{rs}]^{ui}', rt)
        elif op == 15:
            plain(str(signed(ui << 16)), rt)
        elif op in (24, 25):
            s64(f'r[{rs}]+{im}', rt)
        elif op in (32, 36, 33, 37, 35, 39, 55):
            where()
            view, shift = {32: ('msb', 0), 36: ('mb', 0), 33: ('msh', 1), 37: ('mh', 1), 35: ('mi', 2), 39: ('mw', 2), 55: ('mq', 3)}[op]
            plain(f'{view}[a>>{shift}]', rt)
        elif op in (40, 41, 43, 63):
            where()
            view, shift, mask = {40: ('mb', 0, 0xFF), 41: ('mh', 1, 0xFFFF), 43: ('mw', 2, M32), 63: ('mq', 3, 0)}[op]
            e(f'{view}[a>>{shift}]=r[{rt}]' + (f'&{mask}' if mask else ''))
            if op == 43:
                e(f'if a>={RAM + SPR}: E.wrote(a-{RAM + SPR})')
        elif op == 30:
            where()
            e('a=a>>4<<1')
            if rt:
                e(f'r[{rt}]=mq[a]; h[{rt}]=mq[a+1]')
        elif op == 31:
            where()
            e(f'a=a>>4<<1; mq[a]=r[{rt}]; mq[a+1]=h[{rt}]')
        elif op in (34, 38, 42, 46, 26, 27, 44, 45):
            where()
            e(f'E.unaligned({op},a,{rt})')
        elif op == 49:
            where()
            e('x=mf[a>>2]')
            e(f'f[{rt}]=x if x-x==0 else tf(mw[a>>2])')
        elif op == 57:
            where()
            e(f'x=f[{rt}]')
            e('if -3.4e38<x<3.4e38: mf[a>>2]=x')
            e('else: mw[a>>2]=tb(x)')
        elif op == 54:
            where()
            e('a=a>>4<<2')
            if rt:
                e(f'V[{rt * 4}:{rt * 4 + 4}]=[x if x-x==0 else tf(mw[a+k]) for k,x in enumerate(mf[a:a+4])]')
        elif op == 62:
            where()
            e('a=a>>4<<2')
            e(f'for k,x in enumerate(V[{rt * 4}:{rt * 4 + 4}]):')
            e('  if -3.4e38<x<3.4e38: mf[a+k]=x')
            e('  else: mw[a+k]=tb(x)')
        elif op == 17:
            self.fpu(out, w, at)
        elif op == 18:
            self.flagged = MACRO if rs & 16 and computes(w) and self._flags_read(at) else None
            self.vu(out, w, at)
            self.flagged = None
        elif op == 28:
            self.mmi(out, w, at)
        elif op == 16:
            if rs == 0:
                plain('0', rt)
        else:
            self.missing(out, w, at)

    def missing(self, out, w, at):
        out.append(f'raise Stop("unknown instruction {w:08x} at {at:x}")')

    def multiply(self, out, fn, rs, rt, rd, hi):
        out.append(f'E.muldiv({fn},r[{rs}],r[{rt}],{hi})')
        if fn < 26 and rd:
            out.append(f'r[{rd}]=r[{hi + 1}]')

    def muldiv(self, fn, a, b, hi):
        r, unsigned = self.r, fn & 1
        a, b = (a & M32, b & M32) if unsigned else (signed(a), signed(b))
        if fn < 26:
            low, high = a * b, a * b >> 32
        elif b:
            low = abs(a) // abs(b)
            low = -low if (a < 0) != (b < 0) else low
            high = a - low * b
        else:
            low, high = -1 if a >= 0 else 1, a
        r[hi + 1], r[hi] = signed(low), signed(high)

    def unaligned(self, op, at, rt):
        r, ram = self.r, self.ram
        size = 8 if op in (26, 27, 44, 45) else 4
        base, k = at & -size, at & size - 1
        if op in (34, 26):    # left: the bytes from base up to at, into the register's top
            n = k + 1
            keep = r[rt] & (1 << (size - n) * 8) - 1
            r[rt] = signed(int.from_bytes(ram[base:at + 1], 'little') << (size - n) * 8 | keep, size * 8)
        elif op in (38, 27):  # right
            n = size - k
            value = int.from_bytes(ram[at:base + size], 'little')
            r[rt] = signed(r[rt] & ((1 << size * 8) - 1) >> n * 8 << n * 8 | value, size * 8)
        elif op in (42, 44):
            ram[base:at + 1] = ((r[rt] & (1 << size * 8) - 1) >> (size - k - 1) * 8).to_bytes(k + 1, 'little')
        else:
            ram[at:base + size] = (r[rt] & (1 << (size - k) * 8) - 1).to_bytes(size - k, 'little')
        r[0] = 0

    def syscall(self, at):
        self.r[2] = 0

    # -- FPU -------------------------------------------------------------------------------------------------

    def fpu(self, out, w, at):
        rs, ft, fs, fd, fn, e = w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w >> 6 & 31, w & 63, out.append
        d, s, t = f'f[{fd}]', f'f[{fs}]', f'f[{ft}]'
        if rs == 0:
            if ft:
                e(f'r[{ft}]=sg(tb({s}))')
        elif rs == 4:
            e(f'{s}=tf(r[{ft}])')
        elif rs in (2, 6):
            if rs == 2 and ft:
                e(f'r[{ft}]=0x800000 if E.flag else 0')
        elif rs == 20 and fn == 32:
            e(f'{d}=float(sg(tb({s})))')
        elif rs == 16:
            simple = {0: f'{s}+{t}', 1: f'{s}-{t}', 2: f'{s}*{t}', 3: f'dv({s},{t})', 4: f'sq(abs({t}))', 5: f'abs({s})', 6: s, 7: f'-{s}',
                      22: f'dv({s},sq(abs({t})))', 28: f'f[32]+{s}*{t}', 29: f'f[32]-{s}*{t}', 40: f'max({s},{t})', 41: f'min({s},{t})'}
            acc = {24: f'{s}+{t}', 25: f'{s}-{t}', 26: f'{s}*{t}', 30: f'f[32]+{s}*{t}', 31: f'f[32]-{s}*{t}'}
            if fn in simple:
                e(f'{d}={simple[fn]}')
            elif fn in acc:
                e(f'f[32]={acc[fn]}')
            elif fn == 36:
                e(f'{d}=tf(ti({s}))')
            elif fn in (48, 50, 52, 54):
                e('E.flag=' + {48: '0', 50: f'{s}=={t}', 52: f'{s}<{t}', 54: f'{s}<={t}'}[fn])
            else:
                self.missing(out, w, at)
        else:
            self.missing(out, w, at)

    # -- VU0 in macro mode -----------------------------------------------------------------------------------

    def vu(self, out, w, at):
        rs, ft, fs, fd, fn, e = w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w >> 6 & 31, w & 63, out.append
        if not rs & 16:
            if rs == 1:
                if ft:
                    e(f'E.qmfc2({ft},{fs})')
            elif rs == 5:
                if fs:
                    e(f'E.qmtc2({ft},{fs})')
            elif rs == 2:
                if ft:
                    e(f'r[{ft}]=E.control({fs})')
            elif rs == 6:
                e(f'E.control({fs},r[{ft}])')
            else:
                self.missing(out, w, at)
            return
        lanes = [k for k in range(4) if rs >> 3 - k & 1]

        def lane(number, k):
            return f'V[{number * 4 + k}]'

        def put(to, texts):
            """Assign the lanes at once: a source may be the target."""
            if self.flagged is not None and not 0x10 <= (fd << 2 | fn & 3) * (fn >= 60) < 0x18 and (fn < 60 or fd < 12):
                e(f'E.mac[{self.flagged}]=E.signs(({",".join(texts)},),{lanes})')
            if to:
                e(','.join(lane(to, k) for k in lanes) + '=' + ','.join(texts))
        both = {40: '{a}{s}+{t}', 41: '{A}+{s}*{t}', 42: '{s}*{t}', 43: 'max({s},{t})', 44: '{s}-{t}', 45: '{A}-{s}*{t}', 47: 'min({s},{t})'}

        def each(form, second):
            return [form.format(a='', A=lane(32, k), s=lane(fs, k), t=second(k)) for k in lanes]
        kinds = {0: 40, 4: 44, 8: 41, 12: 45, 16: 43, 20: 47, 24: 42}
        if fn < 28:
            return put(fd, each(both[kinds[fn & ~3]], lambda k: lane(ft, fn & 3)))
        if fn in (28, 29, 30, 31):
            return put(fd, each(both[43 if fn == 29 else 47 if fn == 31 else 42], lambda k: 'E.q' if fn == 28 else 'E.i'))
        if fn in (32, 33, 34, 35, 36, 37, 38, 39):
            form = both[{0: 40, 1: 41, 4: 44, 5: 45}[fn - 32 & 5]]
            return put(fd, each(form, lambda k: 'E.i' if fn & 2 else 'E.q'))
        if fn in both:
            return put(fd, each(both[fn], lambda k: lane(ft, k)))
        if fn == 46:   # opmsub
            pairs = ((1, 2), (2, 0), (0, 1))
            if fd:
                e(','.join(lane(fd, k) for k in range(3)) + '=' + ','.join(f'{lane(32, k)}-{lane(fs, a)}*{lane(ft, b)}'
                                                                          for k, (a, b) in enumerate(pairs)))
            return None
        if fn in (56, 57):
            return e(f'E.callms({w >> 6 & 0x7FFF if fn == 56 else -1},{at})')
        if fn in (48, 49, 50, 52, 53):   # iadd, isub, iaddi, iand, ior
            a, b = f'E.vi[{fs & 15}]', f'E.vi[{ft & 15}]'
            imm = signed(fd, 5)
            to, text = (ft, f'{a}+{imm}') if fn == 50 else (fd, {48: f'{a}+{b}', 49: f'{a}-{b}', 52: f'{a}&{b}', 53: f'{a}|{b}'}[fn])
            return e(f'E.vi[{to & 15}]=({text})&65535') if to & 15 else None
        if fn < 60:
            return self.missing(out, w, at)
        code = fd << 2 | fn & 3   # 7 bits
        if code < 0x1C and code & ~3 in (0, 4, 8, 12, 24):
            return put(32, each(both[kinds[code & ~3]], lambda k: lane(ft, code & 3)))
        if 0x10 <= code < 0x18:
            scale = (1, 16, 4096, 32768)[code & 3]
            if code < 0x14:
                return put(ft, [f'sg(tb({lane(fs, k)}))/{scale}' for k in lanes])
            return put(ft, [f'tf(ti({lane(fs, k)},{scale}.0))' for k in lanes])
        if code == 0x1C or code == 0x1E:
            return put(32, each(both[42], lambda k: 'E.q' if code == 0x1C else 'E.i'))
        if code == 0x1D:
            return put(ft, [f'abs({lane(fs, k)})' for k in lanes])
        if code == 0x1F:
            return e(f'E.clip({fs},{ft})')
        if code in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27):
            form = both[{0: 40, 1: 41, 4: 44, 5: 45}[code - 32 & 5]]
            return put(32, each(form, lambda k: 'E.i' if code & 2 else 'E.q'))
        if code in (0x28, 0x29, 0x2A, 0x2C, 0x2D):
            return put(32, each(both[code], lambda k: lane(ft, k)))
        if code == 0x2E:
            pairs = ((1, 2), (2, 0), (0, 1))
            return e(','.join(lane(32, k) for k in range(3)) + '=' + ','.join(f'{lane(fs, a)}*{lane(ft, b)}' for a, b in pairs))
        if code == 0x2F or code == 0x3B:   # nop, waitq
            return None
        if code == 0x30:
            return put(ft, [lane(fs, k) for k in lanes])
        if code == 0x31:
            return put(ft, [lane(fs, (k + 1) % 4) for k in lanes])
        if code in (0x34, 0x35, 0x36, 0x37):   # lqi, sqi, lqd, sqd
            return e(f'E.vumem({code},{fs},{ft},{lanes})')
        if code == 0x38:
            return e(f'E.q=dv({lane(fs, rs & 3)},{lane(ft, rs >> 2 & 3)})')
        if code == 0x39:
            return e(f'E.q=sq(abs({lane(ft, rs >> 2 & 3)}))')
        if code == 0x3A:
            return e(f'E.q=dv({lane(fs, rs & 3)},sq(abs({lane(ft, rs >> 2 & 3)})))')
        if code == 0x3C:
            return e(f'E.vi[{ft & 15}]=tb({lane(fs, rs & 3)})&65535') if ft & 15 else None
        if code == 0x3D:
            return put(ft, [f'tf(sg(E.vi[{fs & 15}],16))' for _k in lanes])
        if code in (0x3E, 0x3F):   # ilwr, iswr
            return e(f'E.vumem({code},{fs},{ft},{lanes})')
        if code in (0x40, 0x41, 0x42, 0x43):   # rnext, rget, rinit, rxor
            return e(f'E.random({code},{fs},{ft},{lanes},{rs & 3})')
        return self.missing(out, w, at)

    def _flags_read(self, at):
        """Whether a cfc2 further on reads the MAC flags of the vector instruction at ``at``. The games leave at least four
        instructions between the two."""
        for word in self.mw[(at >> 2) + 1:(at >> 2) + 40]:
            if word >> 21 == 0x242 and word & 0xFFFF == 17 << 11:
                return True
            if word >> 26 == 18 and word >> 25 & 1 and computes(word):
                return False
        return False

    def qmfc2(self, rt, fs):
        a, b, c, d = map(to_bits, self.v[fs * 4:fs * 4 + 4])
        self.r[rt], self.h[rt] = signed(a | b << 32, 64), signed(c | d << 32, 64)

    def qmtc2(self, rt, fs):
        low, high = self.r[rt] & M64, self.h[rt] & M64
        self.v[fs * 4:fs * 4 + 4] = [to_float(low), to_float(low >> 32), to_float(high), to_float(high >> 32)]

    def control(self, number, value=None):
        if value is None:
            return self.vi[number] if number < 16 else self.mac.get(MACRO, 0) if number == 17 else signed(to_bits(self.i)) if number == 21 else signed(to_bits(self.q)) if number == 22 \
                else self.vi[number] if number in (18, 20) else 0
        if number == 21:
            self.i = to_float(value)
        elif number == 22:
            self.q = to_float(value)
        elif number:
            self.vi[number] = value & (0xFFFF if number < 16 else M32)
        return None

    def clip(self, fs, ft):
        limit, flags = abs(self.v[ft * 4 + 3]), 0
        for k in range(3):
            value = self.v[fs * 4 + k]
            flags |= (value > limit) << k * 2 | (value < -limit) << k * 2 + 1
        self.vi[18] = (self.vi[18] << 6 | flags) & 0xFFFFFF

    def random(self, code, fs, ft, lanes, which):
        state = self.vi[20]
        if code == 0x42:
            state = to_bits(self.v[fs * 4 + which])
        elif code == 0x43:
            state ^= to_bits(self.v[fs * 4 + which])
        elif code == 0x40:
            state = state << 1 & 0x7FFFFF | (state >> 4 ^ state >> 22) & 1
        self.vi[20] = state = state & 0x7FFFFF | 0x3F800000
        if code < 0x42 and ft:
            for k in lanes:
                self.v[ft * 4 + k] = to_float(state)

    def vumem(self, code, fs, ft, lanes):
        vi, v, mf, mw = self.vi, self.v, self.mf, self.mw
        store, reg, pointer = code in (0x35, 0x37, 0x3F), fs if code in (0x35, 0x37) else ft, ft if code in (0x35, 0x37) else fs
        pointer &= 15
        if code in (0x36, 0x37) and pointer:
            vi[pointer] = vi[pointer] - 1 & 0xFFFF
        at = (VU0 + 0x4000 + (vi[pointer] * 16 & 0xFFF)) >> 2
        for k in lanes:
            if code == 0x3E:
                vi[ft & 15] = mw[at + k] & 0xFFFF
            elif code == 0x3F:
                mw[at + k] = vi[ft & 15]
            elif store:
                mw[at + k] = to_bits(v[reg * 4 + k])
            elif reg:
                v[reg * 4 + k] = to_float(mw[at + k])
        if code in (0x34, 0x35) and pointer:
            vi[pointer] = vi[pointer] + 1 & 0xFFFF
        vi[0] = 0

    # -- VU0 programs ----------------------------------------------------------------------------------------

    def callms(self, start, _pc):
        """Run the program at 8-byte step ``start`` (-1: the one CMSAR0 names) to its end."""
        at = (self.vi[27] if start < 0 else start) & 0x1FF
        for _ in range(100000):
            block = self.programs.get(at)
            if block is None:
                block = self.programs[at] = self.translate(at)
            at = block()
            if at < 0:
                return
        raise Stop(f'VU0 program {start:x} does not end')

    @staticmethod
    def signs(values, lanes):
        """The MAC flags of a result: the lanes that are 0 (bits 3-0, x first) and below 0 (bits 7-4)."""
        return sum((x == 0) << 3 - k | (math.copysign(1, x) < 0) << 7 - k for x, k in zip(values, lanes))

    def _flag_sources(self, at):
        """{step: the step whose MAC flags it reads}: four steps back, the last one that computes."""
        steps = []
        for k in range(512):
            lower, upper = self.mw[VU0 + (at + k & 0x1FF) * 8 >> 2], self.mw[VU0 + (at + k & 0x1FF) * 8 + 4 >> 2]
            steps.append((computes(upper),
                          upper >> 31 == 0 and lower >> 25 in (0x18, 0x1A, 0x1B)))
            if upper >> 30 & 1 or upper >> 31 == 0 and lower >> 25 in (0x20, 0x21, 0x24, 0x25):
                break
        found = {}
        for k, (_computes, reads) in enumerate(steps):
            if reads:
                found[at + k & 0x1FF] = next((at + j & 0x1FF for j in range(k - 4, -1, -1) if steps[j][0]), -1)
        return found

    def translate(self, at):
        lines, first, last, sources = [], at, None, self._flag_sources(at)
        for _ in range(512):
            lower, upper = self.mw[VU0 + at * 8 >> 2], self.mw[VU0 + at * 8 + 4 >> 2]
            up, low, jump = [], [], None
            self.flagged = at if at in sources.values() else None
            self.vu(up, upper & 0x1FFFFFF | 0x4A000000, at)
            self.flagged = None
            if upper >> 31:
                low = [f'E.i={to_float(lower)!r}']
            else:
                jump = self.lower(low, lower, at, sources.get(at, -1))
            # Both halves read the registers before the pair: the one the other reads from goes last.
            wrote = [t.split('=')[0] for t in up if t.startswith('V[')]
            reads_upper = ' '.join(t.split('=', 1)[1] if t.startswith('V[') else t for t in low)
            clash = any(name in reads_upper for w in wrote for name in w.split(','))
            lines += low + up if clash else up + low
            if last is not None:
                lines.append(last)
                break
            if upper >> 30 & 1:
                last = 'return -1'
            elif jump:
                lines += jump[0]
                last = jump[1]
            at = at + 1 & 0x1FF
        scope = self.scope
        exec(compile(f'def b():\n E.steps+={len(lines)}\n' + '\n'.join(' ' + t for t in lines), f'vu{first:x}', 'exec'), scope)
        return scope['b']

    def lower(self, out, w, at, flags):
        """One lower instruction; a branch gives (lines now, line after its delay slot)."""
        op, e = w >> 25, out.append
        dest, it, is_, im = w >> 21 & 15, w >> 16 & 31, w >> 11 & 31, signed(w, 11)
        lanes = [k for k in range(4) if dest >> 3 - k & 1]
        if w in (0x8000033C, 0):
            return None
        if op == 0x40:
            fn = w & 63
            if fn in (48, 49, 50, 52, 53) or fn >= 60 and w >> 6 & 31 < 0x11:
                code = (w >> 6 & 31) << 2 | w & 3
                if fn >= 60 and 0x40 <= code < 0x44 or fn < 60 or code >= 0x30:
                    self.vu(out, w & 0x1FFFFFF | 0x4A000000, at)
                    return None
        elif op in (0, 1):
            pointer = is_ if op == 0 else it
            e(f'a={VU0 + 0x4000}+((E.vi[{pointer & 15}]+{im})*16&0xFFF)>>2')
            for k in lanes:
                e(f'V[{it * 4 + k}]=tf(mw[a+{k}])' if op == 0 and it else f'mw[a+{k}]=tb(V[{is_ * 4 + k}])' if op else 'pass')
            return None
        elif op in (4, 5):
            e(f'a={VU0 + 0x4000}+((E.vi[{is_ & 15}]+{im})*16&0xFFF)>>2')
            for k in lanes:
                e(f'E.vi[{it & 15}]=mw[a+{k}]&65535' if op == 4 and it & 15 else f'mw[a+{k}]=E.vi[{it & 15}]' if op == 5 else 'pass')
            return None
        elif op in (8, 9):
            imm = w >> 10 & 0x7800 | w & 0x7FF
            if it & 15:
                e(f'E.vi[{it & 15}]=E.vi[{is_ & 15}]{"+-"[op - 8]}{imm}&65535')
            return None
        elif op in (0x11, 0x12, 0x13, 0x10):   # fcset, fcand, fcor, fceq
            imm = w & 0xFFFFFF
            e({0x11: f'E.vi[18]={imm}', 0x12: f'E.vi[1]=int(E.vi[18]&{imm}!=0)', 0x13: f'E.vi[1]=int(E.vi[18]|{imm}==0xFFFFFF)',
               0x10: f'E.vi[1]=int(E.vi[18]=={imm})'}[op])
            return None
        elif op in (0x18, 0x1A, 0x1B):
            a = f'E.vi[{is_ & 15}]'
            if it & 15:
                e(f't=E.mac.get({flags},0)')
                e(f'E.vi[{it & 15}]=' + {0x18: f'int(t=={a})', 0x1A: f't&{a}', 0x1B: f't|{a}'}[op])
            return None
        elif op == 0x1C:
            if it & 15:
                e(f'E.vi[{it & 15}]=E.vi[18]&0xFFF')
            return None
        elif op in (0x20, 0x21, 0x24, 0x25, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F):
            there, a, b = at + 1 + im & 0x1FF, f'E.vi[{is_ & 15}]', f'E.vi[{it & 15}]'
            if op in (0x21, 0x25) and it & 15:
                e(f't={a}&0x1FF')
                e(f'{b}={at + 2}')
            elif op in (0x24, 0x25):
                e(f't={a}&0x1FF')
            if op in (0x20, 0x21):
                return [], f'return {there}'
            if op in (0x24, 0x25):
                return [], 'return t'
            test = {0x28: f'{a}=={b}', 0x29: f'{a}!={b}', 0x2C: f'{a}>32767', 0x2D: f'0<{a}<32768', 0x2E: f'not 0<{a}<32768', 0x2F: f'{a}<32768'}[op]
            return [f'c={test}'], f'return {there} if c else {at + 2 & 0x1FF}'
        self.missing(out, w, at)
        return None

    # -- multimedia instructions -----------------------------------------------------------------------------

    def mmi(self, out, w, at):
        rs, rt, rd, sh, fn, e = w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w >> 6 & 31, w & 63, out.append
        if fn in (24, 25, 26, 27):   # mult1 ...
            self.multiply(out, fn, rs, rt, rd, 34)
        elif fn in (16, 18):
            if rd:
                e(f'r[{rd}]=r[{34 if fn == 16 else 35}]')
        elif fn in (17, 19):
            e(f'r[{34 if fn == 17 else 35}]=r[{rs}]')
        elif fn in (0, 1):
            e(f't=r[33]&{M32}|(r[32]&{M32})<<32')
            e(f't+=(r[{rs}]&{M32})*(r[{rt}]&{M32})' if fn else f't+=sg(r[{rs}])*sg(r[{rt}])')
            e('r[33]=sg(t); r[32]=sg(t>>32)')
            if rd:
                e(f'r[{rd}]=r[33]')
        elif (fn, sh) in _PLAIN:
            if rd:
                low, high = (t.format(a=f'r[{rs}]', b=f'r[{rt}]', A=f'h[{rs}]', B=f'h[{rt}]') for t in _PLAIN[fn, sh])
                e(f'r[{rd}],h[{rd}]={low},{high}')
        elif fn == 4 or (fn, sh) in _MMI or fn in (52, 54, 55, 60, 62, 63):
            if rd:
                e(f'E.wide({fn},{sh},{rs},{rt},{rd})')
        else:
            self.missing(out, w, at)

    def wide(self, fn, sh, rs, rt, rd):
        r, h = self.r, self.h
        a, b = r[rs] & M64 | (h[rs] & M64) << 64, r[rt] & M64 | (h[rt] & M64) << 64
        if fn == 4:   # plzcw
            words = [signed(a >> i * 32) for i in (0, 1)]
            value = sum((31 - ((~x if x < 0 else x).bit_length())) << i * 32 for i, x in enumerate(words)) | (h[rd] & M64) << 64
        elif fn in (52, 54, 55, 60, 62, 63):
            size = 16 if fn < 56 else 32
            n = sh & size - 1
            parts = [b >> i & (1 << size) - 1 for i in range(0, 128, size)]
            parts = [x << n if fn in (52, 60) else x >> n if fn in (54, 62) else signed(x, size) >> n for x in parts]
            value = _join(parts, size)
        else:
            value = _MMI[fn, sh](self, a, b, rd)
        r[rd], h[rd] = signed(value, 64), signed(value >> 64, 64)


def _split(value, size, sign=False):
    return _LANES[size, sign].unpack((value & _ALL).to_bytes(16, 'little'))


def _join(parts, size):
    mask = (1 << size) - 1
    return int.from_bytes(_LANES[size, False].pack(*[x & mask for x in parts]), 'little')


_LANES = {(size, sign): struct.Struct('<' + (code if sign else code.upper()) * (128 // size))
          for size, code in ((8, 'b'), (16, 'h'), (32, 'i'), (64, 'q')) for sign in (False, True)}


def _each(size, function, sign=True):
    return lambda _e, a, b, _d: _join([function(x, y) for x, y in zip(_split(a, size, sign), _split(b, size, sign))], size)


def _saturate(size, sign=True):
    low, high = (-(1 << size - 1), (1 << size - 1) - 1) if sign else (0, (1 << size) - 1)
    return lambda x: max(low, min(high, x))


def _pick(size, order):
    """Lanes of (b's lanes, then a's)."""
    lanes = itemgetter(*[i * size // 8 + k for i in order for k in range(size // 8)])
    return lambda _e, a, b, _d: int.from_bytes(bytes(lanes((b | a << 128).to_bytes(32, 'little'))), 'little')


def _qfsrv(e, a, b, _d):
    return (a << 128 | b) >> e.sa & (1 << 128) - 1


_PLAIN = {(9, 14): ('{b}', '{a}'), (41, 14): ('{A}', '{B}'), (9, 18): ('{a}&{b}', '{A}&{B}'), (9, 19): ('{a}^{b}', '{A}^{B}'),
          (41, 18): ('{a}|{b}', '{A}|{B}'), (41, 19): ('~({a}|{b})', '~({A}|{B})')}
_ALL = (1 << 128) - 1
_MMI = {(8, 0): _each(32, lambda x, y: x + y), (8, 1): _each(32, lambda x, y: x - y), (8, 2): _each(32, lambda x, y: -(x > y)),
        (8, 3): _each(32, max), (8, 4): _each(16, lambda x, y: x + y), (8, 5): _each(16, lambda x, y: x - y),
        (8, 6): _each(16, lambda x, y: -(x > y)), (8, 7): _each(16, max), (8, 8): _each(8, lambda x, y: x + y),
        (8, 9): _each(8, lambda x, y: x - y), (8, 10): _each(8, lambda x, y: -(x > y)),
        (8, 16): _each(32, lambda x, y: _saturate(32)(x + y)), (8, 17): _each(32, lambda x, y: _saturate(32)(x - y)),
        (8, 18): _pick(32, (0, 4, 1, 5)), (8, 19): _pick(32, (0, 2, 4, 6)), (8, 20): _each(16, lambda x, y: _saturate(16)(x + y)),
        (8, 21): _each(16, lambda x, y: _saturate(16)(x - y)), (8, 22): _pick(16, (0, 8, 1, 9, 2, 10, 3, 11)),
        (8, 23): _pick(16, (0, 2, 4, 6, 8, 10, 12, 14)), (8, 26): _pick(8, sum(((i, 16 + i) for i in range(8)), ())),
        (8, 27): _pick(8, tuple(range(0, 32, 2))),
        (8, 30): lambda _e, _a, b, _d: _join([(x & 31) << 3 | (x >> 5 & 31) << 11 | (x >> 10 & 31) << 19 | (x >> 15 & 1) << 31
                                             for x in _split(b, 32)], 32),
        (8, 31): lambda _e, _a, b, _d: _join([x >> 3 & 31 | (x >> 11 & 31) << 5 | (x >> 19 & 31) << 10 | (x >> 31) << 15
                                             for x in _split(b, 32)], 32),
        (40, 1): lambda _e, _a, b, _d: _join([abs(x) for x in _split(b, 32, True)], 32), (40, 2): _each(32, lambda x, y: -(x == y)),
        (40, 3): _each(32, min), (40, 5): lambda _e, _a, b, _d: _join([abs(x) for x in _split(b, 16, True)], 16),
        (40, 6): _each(16, lambda x, y: -(x == y)), (40, 7): _each(16, min), (40, 10): _each(8, lambda x, y: -(x == y)),
        (40, 16): _each(32, lambda x, y: _saturate(32, False)(x + y), False), (40, 17): _each(32, lambda x, y: _saturate(32, False)(x - y), False),
        (40, 18): _pick(32, (2, 6, 3, 7)), (40, 22): _pick(16, (4, 12, 5, 13, 6, 14, 7, 15)),
        (40, 24): _each(8, lambda x, y: _saturate(8, False)(x + y), False), (40, 25): _each(8, lambda x, y: _saturate(8, False)(x - y), False),
        (40, 26): _pick(8, sum(((8 + i, 24 + i) for i in range(8)), ())), (40, 27): _qfsrv,
        (9, 14): _pick(64, (0, 2)), (9, 18): lambda _e, a, b, _d: a & b, (9, 19): lambda _e, a, b, _d: a ^ b,
        (8, 24): _each(8, lambda x, y: _saturate(8)(x + y)), (8, 25): _each(8, lambda x, y: _saturate(8)(x - y)),
        (9, 10): _pick(16, (0, 12, 1, 13, 2, 14, 3, 15)), (9, 26): _pick(16, (2, 1, 0, 3, 6, 5, 4, 7)), (9, 27): _pick(16, (3, 2, 1, 0, 7, 6, 5, 4)),
        (9, 30): _pick(32, (2, 1, 0, 3)), (9, 31): _pick(32, (1, 2, 0, 3)),
        (9, 8): lambda e, _a, _b, _d: _join([e.r[32], e.r[32] >> 32, e.h[32], e.h[32] >> 32], 32),
        (9, 9): lambda e, _a, _b, _d: _join([e.r[33], e.r[33] >> 32, e.h[33], e.h[33] >> 32], 32),
        (41, 14): lambda _e, a, b, _d: a >> 64 | (b >> 64) << 64, (41, 18): lambda _e, a, b, _d: a | b,
        (41, 19): lambda _e, a, b, _d: ~(a | b) & _ALL, (41, 10): _pick(16, (0, 8, 2, 10, 4, 12, 6, 14)),
        (41, 26): _pick(16, (0, 2, 1, 3, 4, 6, 5, 7)), (41, 27): _pick(16, (0, 0, 0, 0, 4, 4, 4, 4)), (41, 30): _pick(32, (0, 2, 1, 3))}
