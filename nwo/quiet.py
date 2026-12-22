"""Run a Python script or module with all its windows on a separate, invisible Windows desktop.

    python -m nwo.quiet script.py [arguments]
    python -m nwo.quiet -m unittest tests.test_layout

For captures and GUI checks while someone works on the PC: no window appears, none takes the focus or a place in the task
bar, and OpenGL draws and reads back (``capture_png``) as on the normal desktop. Output, exit code and working directory are
the script's own. Ending this process ends the script and what it started. Elsewhere than on Windows it just runs the script.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

DESKTOP = "nwo-quiet"
GENERIC_ALL = 0x10000000
CREATE_SUSPENDED = 0x4
STARTF_USESTDHANDLES = 0x100
KILL_ON_JOB_CLOSE = 0x2000
EXTENDED_LIMITS = 9   # JobObjectExtendedLimitInformation
STANDARD = (-10, -11, -12)   # input, output, error
INHERIT = 1
INVALID = ctypes.c_void_p(-1).value


class _Startup(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("reserved", ctypes.c_wchar_p), ("desktop", ctypes.c_wchar_p), ("title", ctypes.c_wchar_p),
                *((name, ctypes.c_uint32) for name in ("x", "y", "width", "height", "columns", "rows", "fill", "flags")),
                ("show", ctypes.c_uint16), ("reserved_size", ctypes.c_uint16), ("reserved_data", ctypes.c_void_p),
                ("handles", ctypes.c_void_p * 3)]


class _Process(ctypes.Structure):
    _fields_ = [("process", ctypes.c_void_p), ("thread", ctypes.c_void_p), ("process_id", ctypes.c_uint32), ("thread_id", ctypes.c_uint32)]


class _Limits(ctypes.Structure):   # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", ctypes.c_uint32), ("minimum", ctypes.c_size_t),
                ("maximum", ctypes.c_size_t), ("processes", ctypes.c_uint32), ("affinity", ctypes.c_size_t), ("priority", ctypes.c_uint32),
                ("scheduling", ctypes.c_uint32), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]


def run(arguments):
    """The exit code of ``python <arguments>`` run on the invisible desktop."""
    command = [sys.executable, *arguments]
    if os.name != "nt":
        return subprocess.call(command)
    kernel, user = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("user32", use_last_error=True)
    pointer = ctypes.c_void_p
    for call, result, types in (
            (user.CreateDesktopW, pointer, (ctypes.c_wchar_p, pointer, pointer, ctypes.c_uint32, ctypes.c_uint32, pointer)),
            (kernel.CreateJobObjectW, pointer, (pointer, ctypes.c_wchar_p)),
            (kernel.SetInformationJobObject, ctypes.c_int, (pointer, ctypes.c_int, pointer, ctypes.c_uint32)),
            (kernel.AssignProcessToJobObject, ctypes.c_int, (pointer, pointer)),
            (kernel.GetStdHandle, pointer, (ctypes.c_int32,)),
            (kernel.SetHandleInformation, ctypes.c_int, (pointer, ctypes.c_uint32, ctypes.c_uint32)),
            (kernel.CreateProcessW, ctypes.c_int, (ctypes.c_wchar_p, ctypes.c_wchar_p, pointer, pointer, ctypes.c_int, ctypes.c_uint32,
                                                   pointer, ctypes.c_wchar_p, pointer, pointer)),
            (kernel.ResumeThread, ctypes.c_uint32, (pointer,)),
            (kernel.TerminateProcess, ctypes.c_int, (pointer, ctypes.c_uint32)),
            (kernel.WaitForSingleObject, ctypes.c_uint32, (pointer, ctypes.c_uint32)),
            (kernel.GetExitCodeProcess, ctypes.c_int, (pointer, pointer))):
        call.restype, call.argtypes = result, types

    def check(value):
        if not value:
            raise ctypes.WinError(ctypes.get_last_error())
        return value

    check(user.CreateDesktopW(DESKTOP, None, None, 0, GENERIC_ALL, None))   # opens it when it exists; gone with its last user
    job, limits = check(kernel.CreateJobObjectW(None, None)), _Limits(flags=KILL_ON_JOB_CLOSE)
    check(kernel.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)))
    startup, process = _Startup(cb=ctypes.sizeof(_Startup), desktop=DESKTOP, flags=STARTF_USESTDHANDLES), _Process()
    for i, number in enumerate(STANDARD):
        handle = kernel.GetStdHandle(number)
        if handle and handle != INVALID:
            kernel.SetHandleInformation(handle, INHERIT, INHERIT)
        startup.handles[i] = handle
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
    sys.stdout.flush()
    check(kernel.CreateProcessW(None, line, None, None, True, CREATE_SUSPENDED, None, None, ctypes.byref(startup), ctypes.byref(process)))
    if not kernel.AssignProcessToJobObject(job, process.process):   # never leave an invisible program behind
        error = ctypes.get_last_error()
        kernel.TerminateProcess(process.process, 1)
        raise ctypes.WinError(error)
    kernel.ResumeThread(process.thread)
    while kernel.WaitForSingleObject(process.process, 200):   # short waits, so that Ctrl+C gets through
        pass
    code = ctypes.c_uint32()
    check(kernel.GetExitCodeProcess(process.process, ctypes.byref(code)))
    return code.value


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(run(sys.argv[1:]))
