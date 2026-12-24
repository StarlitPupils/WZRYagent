"""Optional guarded CPython 3.13 DLL; retain the GIL throughout validation."""
import ctypes,platform,struct,sys,sysconfig
from pathlib import Path
available=False
BINARY_PATH=Path(__file__).with_name('_json_guard_gil313_v2.dll')
if not BINARY_PATH.is_file():BINARY_PATH=Path(__file__).with_name('_json_guard_gil313.dll')
if (sys.platform=='win32' and platform.python_implementation()=='CPython' and sys.version_info[:2]==(3,13)
        and struct.calcsize('P')==8 and not sysconfig.get_config_var('Py_GIL_DISABLED')
        and not hasattr(sys,'gettotalrefcount') and BINARY_PATH.is_file()):
    # Check the object prefix used by this exact GIL-enabled build before load.
    probes=(None,True,0,1.,'',{},[],())
    if all(ctypes.c_void_p.from_address(id(value)+8).value==id(type(value)) for value in probes):
        try:
            _library=ctypes.PyDLL(str(BINARY_PATH));_check=_library.honor_json_supported
            _check.argtypes=(ctypes.py_object,);_check.restype=ctypes.c_int;available=True
        except OSError:pass


def is_supported(value):
    if not available:return False
    return bool(_check(value))
