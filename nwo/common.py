"""Deterministic output, Windows path handling, and integrity helpers."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def settings_dir():
    """Per-user settings folder. Settings saved under the browser's old names are copied over once."""
    base = Path(os.environ.get('APPDATA', Path.home()))
    folder = base / 'NWO Asset Browser'
    for old in (base / 'RC2016 Asset Browser', base / 'PS4 Animation Extractor'):
        if not folder.exists() and old.is_dir():
            shutil.copytree(old, folder)
    return folder


def _settings_file():
    return settings_dir() / 'settings.json'


def read_settings(path):
    """A JSON settings file as a dict; {} when it is missing. A damaged file is renamed to ``<name>.damaged``, so the
    next save does not replace it with a nearly empty one."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            return data
    except OSError:
        return {}
    except ValueError:
        pass
    try:
        os.replace(path, path.with_name(path.name + '.damaged'))
    except OSError:
        pass
    return {}


def write_settings(path, values):
    """Save a JSON settings file whole or not at all (a new file replaces the old one). Best-effort: never raises
    OSError, and a save that fails leaves the old file."""
    for attempt in range(3):
        try:
            return write(path, json.dumps(values, indent=2).encode('utf-8'))
        except PermissionError:   # another reader has the file open for a moment (Windows)
            time.sleep(0.02)
        except OSError:
            return


def _read_settings_file():
    return read_settings(_settings_file())


_REMEMBERED = {}   # settings key -> (variable, its value before any saved value was restored), for reset_remembered


def remember_var(variable, key, allowed=None):
    """Restore a Tk variable from the settings file and save every later change under key.

    Booleans are stored as "1"/"0"; a stored text outside allowed is ignored, so the variable keeps
    its default.  Reading and writing the settings file are best-effort and never raise."""
    is_flag = isinstance(variable.get(), bool)
    _REMEMBERED[key] = (variable, variable.get())
    stored = _read_settings_file().get(key)
    if isinstance(stored, str):
        value = stored == '1' if is_flag else stored
        if is_flag or allowed is None or value in allowed:
            variable.set(value)

    def save(*_args):
        value = variable.get()
        data = _read_settings_file()
        data[key] = ('1' if value else '0') if is_flag else str(value)
        write_settings(_settings_file(), data)

    variable.trace_add('write', save)
    return variable


def reset_remembered():
    """Every remember_var variable back to its default, with its saved value removed; other settings stay.
    Setting a variable saves its default again, so the file then holds the defaults."""
    data = _read_settings_file()
    for key in _REMEMBERED:
        data.pop(key, None)
    write_settings(_settings_file(), data)
    for variable, default in _REMEMBERED.values():
        variable.set(default)


def run_captured(command, env=None, cancelled=lambda: False):
    """(exit code, stdout and stderr) of a hidden child process; killed as soon as ``cancelled()`` is true."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    while True:
        try:
            output, _ = process.communicate(timeout=0.2)
            return process.returncode, output
        except subprocess.TimeoutExpired:
            if cancelled():
                process.kill()


def extended(path):
    p = os.path.abspath(path)
    if os.name != 'nt' or p.startswith('\\\\?\\'):
        return p
    return '\\\\?\\UNC\\' + p[2:] if p.startswith('\\\\') else '\\\\?\\' + p


def read(path):
    with open(extended(path), 'rb') as f:
        return f.read()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(extended(path), 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    os.makedirs(extended(path.parent), exist_ok=True)
    temp = extended(str(path) + '.tmp')
    with open(temp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, extended(path))


def dump(path, value):
    write(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def load(path):
    return json.loads(read(path))


def zip_json(path, value):
    write(path, gzip.compress(json.dumps(value, separators=(',', ':'), allow_nan=False).encode(), mtime=0))


def unzip_json(path):
    return json.loads(gzip.decompress(read(path)))


def safe_name(name):
    stem = re.sub(r'[^A-Za-z0-9_.-]', '_', name).strip(' .')[:64] or 'asset'
    if stem.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *('COM'+str(i) for i in range(10)), *('LPT'+str(i) for i in range(10))}:
        stem = '_' + stem
    return stem


def asset_path(value):
    value = value.strip('"').replace('\\', '/').lower()
    parts = value.split('/')
    if not value or any(p in ('', '.', '..') for p in parts) or ':' in value or value.startswith('/'):
        raise ValueError('Unsafe archive asset path: ' + value)
    return '/'.join(parts)


def disk_asset(value):
    # Preserve hierarchy and ordinary source names. Encode characters Windows cannot store.
    return '/'.join(''.join('%%%02X' % ord(c) if c in '<>:"|?*%' or ord(c) < 32 else c for c in p).rstrip(' .')
                    if p.split('.')[0].upper() not in {'CON','PRN','AUX','NUL',*('COM'+str(i) for i in range(10)),*('LPT'+str(i) for i in range(10))}
                    else '%5F'+p for p in asset_path(value).split('/'))


def ensure_separate(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('OutputRoot and ExtractedRoot must be disjoint directories')
    return source, output


def promote(candidate, final, force=False):
    """Atomic publication after validation, with an OS-level no-clobber operation."""
    candidate,final=Path(candidate),Path(final)
    if final.exists() and not force:
        raise FileExistsError('Final already exists; -Force is required: '+str(final))
    temp=final.with_suffix('.blend.tmp')
    shutil.copyfile(candidate,temp)
    if force:os.replace(temp,final)
    elif os.name=='nt':os.rename(temp,final)
    else:
        os.link(temp,final);temp.unlink()
