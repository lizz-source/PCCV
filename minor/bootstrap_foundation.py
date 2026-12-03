"""Materialize SHA256-locked files already present in the merged release."""
from pathlib import Path,PurePosixPath
import csv,hashlib,shutil

def prepare():
    minor=Path(__file__).resolve().parent;root=minor.parent;dest=minor/'foundation'
    with (dest/'MANIFEST.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        rel=PurePosixPath(row['file']);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in row['file']
        source=root.joinpath(*rel.parts);target=dest.joinpath(*rel.parts)
        assert source.resolve().is_relative_to(root.resolve()) and target.resolve().is_relative_to(dest.resolve())
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256'],str(source)
        if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==row['sha256'],str(target)
        else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    return len(rows)

if __name__=='__main__':print('Prepared locked foundation files:',prepare())
