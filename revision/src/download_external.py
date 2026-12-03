"""Fetch locked author sources and optionally build the Windows C++ extension."""
from pathlib import Path
import argparse, urllib.request, zipfile, io, json, shutil, subprocess, sys, sysconfig, csv, hashlib

root=Path(__file__).resolve().parents[1]
pins={'FFmgll/oddshap':'4fc6a47619a759dce462899580080fac67f53649',
      'rtealwitter/regressionMSR':'1b092acb673e41d971e5657b9422eadaf3a74f8d'}
parser=argparse.ArgumentParser();parser.add_argument('--build-windows',action='store_true');args=parser.parse_args()
for repository,tree_sha in pins.items():
    dest=root/'external'/repository.split('/')[-1]
    if not dest.exists():
        request=urllib.request.Request(f'https://codeload.github.com/{repository}/zip/{tree_sha}',headers={'User-Agent':'PCCV-revision'})
        with urllib.request.urlopen(request,timeout=120) as response:archive=response.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for name in z.namelist():
                relative=Path(*name.split('/')[1:])
                if '..' in relative.parts or name.endswith('/'):continue
                if relative.suffix not in ['.py','.toml','.txt','.md','.cc','.cpp','.hpp','.h','.pyx']:continue
                if not (str(relative).replace('\\','/').startswith(('src/','shapiq_local/src/','regressionMSR/')) or len(relative.parts)==1):continue
                path=dest/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name))
    print(repository,tree_sha,flush=True)
manifest=root/'AUTHOR_SOURCE_MANIFEST.csv'
if manifest.exists():
    with manifest.open(encoding='utf-8-sig',newline='') as stream:source_rows=list(csv.DictReader(stream))
    for row in source_rows:
        path=root/'external'/row['source']/row['relative_path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Author source differs from the experimental snapshot: '+str(path))
    print('Verified author-source hashes',len(source_rows),flush=True)
if args.build_windows:
    import numpy as np
    folder=root/'external/oddshap/src/oddshap/interventional/cpp_implementation'
    compiler=shutil.which('g++')
    if compiler is None:raise RuntimeError('Put a MinGW C++ compiler on PATH, or build the author setup.py with a configured C++ toolchain.')
    output='../cpp_implementation'+sysconfig.get_config_var('EXT_SUFFIX')
    command=[compiler,'-shared','-O3','-static-libgcc','-static-libstdc++','-I'+sysconfig.get_paths()['include'],
             '-I'+np.get_include(),'cext.cc','conversion.cpp','interactions.cpp','-L'+str(Path(sys.base_prefix)/'libs'),'-lpython312','-o',output]
    subprocess.run(command,cwd=folder,check=True)
print('DONE external setup')
