"""Run from the Swarm-Flow root to build the external Linux UE module in place.

Reuse the compiled picker project's toolchain and shared headers without invoking
UBT on the active project. The output goes beside BrowserPicker.uplugin.
"""
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory

engine = Path.cwd() / 'UE5/Engine'
picker = Path.cwd() / 'datasets/multidrone_language/ue/ManualSceneSelection'
flags = picker / 'Intermediate/Build/Linux/x64/UnrealEditor/Development/ManualSceneSelection'
plugin = Path(__file__).resolve().parent
source = plugin / 'Source/BrowserPicker/Private/BrowserPicker.cpp'
binary = plugin / 'Binaries/Linux'
binary.mkdir(parents=True, exist_ok=True)
library = 'libUnrealEditor-BrowserPicker.so'

link_script = (flags / 'Link-libUnrealEditor-ManualSceneSelection.so.sh').read_text()
compiler = next(shlex.split(line)[0] for line in link_script.splitlines() if '.link.rsp' in line)
compile_args = shlex.split((flags / 'ManualSceneSelection.cpp.o.rsp').read_text())
link_args = shlex.split((flags / 'libUnrealEditor-ManualSceneSelection.so.link.rsp').read_text())
with TemporaryDirectory(dir=plugin) as work:
    definitions = Path(work) / 'Definitions.BrowserPicker.h'
    header = (flags / 'Definitions.ManualSceneSelection.h').read_text()
    definitions.write_text(header.replace('ManualSceneSelection', 'BrowserPicker')
                          .replace('MANUALSCENESELECTION', 'BROWSERPICKER'))
    obj = Path(work) / 'BrowserPicker.o'
    compile_args[compile_args.index('-include') + 1] = str(definitions)
    end = next(i for i, arg in enumerate(compile_args) if arg.endswith('/ManualSceneSelection.cpp'))
    subprocess.run([compiler, *compile_args[:end], '-include', flags / 'PerModuleInline.gen.cpp',
                    '-g0', source, '-o', obj], cwd=engine / 'Source', check=True)

    output = Path(work) / library
    link_args[link_args.index('-o') + 1] = str(output)
    index = next(i for i, arg in enumerate(link_args) if arg.startswith('-Wl,@'))
    link_args[index:index + 1] = [obj, '-Wl,-soname,' + library, '-L../Binaries/Linux',
                                  f'-Wl,-rpath,{engine}/Binaries/Linux']
    link_args.remove('-lUnrealEditor-AirSim')
    subprocess.run([compiler, *link_args], cwd=engine / 'Source', check=True)
    output.replace(binary / library)

build_id = json.loads((picker / 'Binaries/Linux/UnrealEditor.modules').read_text())['BuildId']
manifest = {'BuildId': build_id, 'Modules': {'BrowserPicker': library}}
(binary / 'UnrealEditor.modules').write_text(json.dumps(manifest, indent=2) + '\n')
