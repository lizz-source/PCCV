"""Export the verified, frozen original-style GA without rerunning image generation.

PNG and SVG export require Python's standard library. Optional PDF export uses
ReportLab (pip install reportlab). SVG/PDF are raster containers, not editable
vector artwork. The empirical inputs and estimator programs are unchanged.
"""
from pathlib import Path
import argparse,base64,csv,hashlib,json,shutil,statistics,struct

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'graphical_abstract'
def sha(data):return hashlib.sha256(data).hexdigest()
def export(output_dir=None,with_pdf=False):
    source=ASSETS/'GA.png';data=source.read_bytes()
    note=json.loads((ASSETS/'GA_source_note.json').read_text(encoding='utf-8'))
    assert sha(data)==note['png_sha256'],'GA asset changed; revalidate its numerical labels before updating the recorded hash.'
    assert data[:8]==b'\x89PNG\r\n\x1a\n'
    width,height=struct.unpack('>II',data[16:24])
    assert [width,height]==note['pixels']
    release=ROOT.parent
    with (release/'publication/manuscript_tables/Table_07.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    row=next(r for r in rows if r['Target and budget'].startswith('12-carrier conditional'))
    assert int(row['Cases'])==51
    assert [format(float(row[k]),'.4f') for k in ['Allocation','MC','PCCV']]==['1.2219','0.0812','0.0762']
    with (release/'revision/out/compression_60_current.csv').open(encoding='utf-8-sig',newline='') as f:
        speeds=[float(r['speedup']) for r in csv.DictReader(f)]
    assert len(speeds)==60 and format(statistics.median(speeds),'.2f')=='23.30'
    out=Path(output_dir) if output_dir else ASSETS
    out.mkdir(parents=True,exist_ok=True)
    target=out/'GA.png'
    if target.resolve()!=source.resolve():shutil.copy2(source,target)
    description='Original-style carrier deletion, compressed inference and PCCV workflow; a real-community rank example and 51 exact 12-carrier conditional subgames at budget 32.'
    # A self-contained preview/export wrapper preserves the PNG pixels exactly.
    svg=f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}px" height="{height}px" viewBox="0 0 {width} {height}">
  <title>Graphical abstract</title>
  <desc>{description} This SVG embeds verified raster artwork; it is not an editable vector reconstruction.</desc>
  <image width="{width}" height="{height}" xlink:href="data:image/png;base64,{base64.b64encode(data).decode('ascii')}"/>
</svg>
'''
    (out/'GA.svg').write_text(svg,encoding='utf-8')
    if with_pdf:
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
        # Native pixel dimensions at 300 dpi; the embedded bitmap is lossless.
        page=(width*72/300,height*72/300)
        pdf=canvas.Canvas(str(out/'GA.pdf'),pagesize=page,pageCompression=1,invariant=1)
        pdf.setTitle('Graphical abstract')
        pdf.setSubject(description)
        pdf.drawImage(ImageReader(str(source)),0,0,width=page[0],height=page[1],mask='auto')
        pdf.showPage();pdf.save()
    if out.resolve()!=ASSETS.resolve():shutil.copy2(ASSETS/'GA_source_note.json',out/'GA_source_note.json')
    print('Exported verified original-style GA:',out)
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--pdf',action='store_true',help='Also export a lossless raster-container PDF; requires ReportLab.')
    args=parser.parse_args();export(args.output_dir,args.pdf)
