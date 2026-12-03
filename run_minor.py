"""Run second-round diagnostics from the merged code/data release."""
from pathlib import Path
import importlib.util,subprocess,sys
root=Path(__file__).resolve().parent
if __name__=='__main__':
    if not any(arg in ['-h','--help'] for arg in sys.argv[1:]):
        spec=importlib.util.spec_from_file_location('locked_foundation',root/'minor/bootstrap_foundation.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        print('Locked foundation files:',module.prepare(),flush=True)
    subprocess.run([sys.executable,str(root/'minor/reproduce.py'),*sys.argv[1:]],cwd=root,check=True)
