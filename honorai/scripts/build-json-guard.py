"""Build the optional local CPython JSON guard; standard Python remains fallback."""
from pathlib import Path
import os,subprocess,sys
from setuptools import Distribution,Extension
ROOT=Path(__file__).resolve().parents[1]
if os.name=='nt':
    vswhere=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
    installation=subprocess.check_output([str(vswhere),'-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip()
    tools=sorted((Path(installation)/'VC/Tools/MSVC').glob('*/bin/Hostx64/x64'))[-1]
    build=ROOT/'.runtime/json-guard-build';build.mkdir(parents=True,exist_ok=True);obj=build/'strict_json_guard.obj'
    subprocess.run([str(tools/'cl.exe'),'/nologo','/O2','/GS-','/DHONOR_GIL313_STANDALONE','/c',str(ROOT/'native/strict_json_guard.c'),'/Fo'+str(obj)],check=True)
    library=Path(sys.base_prefix)/'libs/python313.lib'
    subprocess.run([str(tools/'link.exe'),'/NOLOGO','/DLL','/NOENTRY','/NODEFAULTLIB','/MACHINE:X64','/DYNAMICBASE','/NXCOMPAT',
        '/OUT:'+str(ROOT/'hok_ai/_json_guard_gil313_v2.dll'),str(obj),str(library)],check=True)
    raise SystemExit(0)
distribution=Distribution({'name':'honor-json-guard','ext_modules':[
    Extension('hok_ai._json_guard',sources=[str(ROOT/'native/strict_json_guard.c')])]})
command=distribution.get_command_obj('build_ext');command.inplace=True
command.build_lib=str(ROOT);command.build_temp=str(ROOT/'.runtime/json-guard-build')
distribution.run_command('build_ext')
