"""
Opt a process out of Windows power throttling ("efficiency mode", EcoQoS).

Windows 11 may throttle windowless background processes and keep them on the
slower efficiency cores. The launcher calls no_throttle(pid) for every job it
starts or adopts, so jobs can use the performance cores. Documented API:
SetProcessInformation(ProcessPowerThrottling) with ControlMask =
PROCESS_POWER_THROTTLING_EXECUTION_SPEED and StateMask = 0.

    python -m revision1.power <pid> [<pid> ...]   # opt the given processes out
"""

import ctypes
import sys
from ctypes import wintypes

PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
ProcessPowerThrottling = 4  # PROCESS_INFORMATION_CLASS


class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.restype = wintypes.HANDLE
_k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_k32.SetProcessInformation.restype = wintypes.BOOL
_k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


def no_throttle(pid: int) -> bool:
    """Turn off execution-speed throttling for one process. Returns True on success."""
    h = _k32.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        state = PROCESS_POWER_THROTTLING_STATE(
            PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            0)  # control these bits, state 0 = never throttle
        return bool(_k32.SetProcessInformation(h, ProcessPowerThrottling, ctypes.byref(state), ctypes.sizeof(state)))
    finally:
        _k32.CloseHandle(h)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(arg, no_throttle(int(arg)))
