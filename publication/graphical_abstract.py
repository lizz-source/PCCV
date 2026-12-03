<<<<<<< HEAD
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
=======
"""Editable vector graphical summary of the revised computational study."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,FancyBboxPatch,FancyArrowPatch

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
ink='#203740';teal='#087E78';muted='#61797F';pale='#E5EFEB';line='#C4D3D0'
fig=plt.figure(figsize=(11,5.6),facecolor='#FAF9F5')
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def text(x,y,s,size=12,**kw):ax.text(x,y,s,ha='center',va='center',fontsize=size,color=kw.pop('color',ink),**kw)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=18,lw=1.8,color=muted))

# Community schematic. Colors identify illustrative carrier rows, not species.
ax.add_patch(Ellipse((.15,.70),.19,.19*11/5.6,facecolor=pale,edgecolor='none',transform=ax.transAxes))
for x,y,angle,color in[(.105,.75,30,teal),(.19,.73,-25,'#89ADA5'),(.118,.65,-30,'#A6C1B8'),(.193,.64,25,teal),(.155,.78,-20,'#B9CDC5')]:
    patch=FancyBboxPatch((x-.024,y-.012),.048,.024,boxstyle='round,pad=.002,rounding_size=.013',facecolor=color,edgecolor='none')
    from matplotlib.transforms import Affine2D
    patch.set_transform(Affine2D().rotate_deg_around(x,y,angle)+ax.transData);ax.add_patch(patch)
for x,y in[(.085,.68),(.18,.80),(.20,.59)]:ax.plot(x,y,'o',color='#ADC8BD',ms=6)
text(.15,.49,'Pathway sensitivity',14,fontweight='bold')
text(.15,.44,'One community · one coordinate',10,color=muted)
arrow((.28,.69),(.34,.69))

# A compact network and PCCV module, with explicit residual correction.
ax.add_patch(FancyBboxPatch((.36,.60),.14,.18,boxstyle='round,pad=.012,rounding_size=.025',facecolor='#DCEBE5',edgecolor='none'))
for x1,x2 in[(.385,.43),(.43,.475)]:
    for y1 in[.635,.69,.745]:
        for y2 in[.635,.69,.745]:ax.plot([x1,x2],[y1,y2],color='#89ADA5',lw=.65)
for x in[.385,.43,.475]:
    for y in[.635,.69,.745]:ax.plot(x,y,'o',color=teal,ms=5)
arrow((.52,.69),(.55,.69))
ax.add_patch(Ellipse((.60,.69),.096,.096*11/5.6,facecolor=teal,edgecolor='none'))
text(.60,.69,'PCCV',14,color='white',fontweight='bold')
text(.49,.49,'Composition model + PCCV',14,fontweight='bold')
text(.49,.44,'Surrogate + sampled correction',10,color=muted)
arrow((.66,.69),(.71,.69))

ax.plot([.79,.79],[.57,.81],color='#A7BBB6',lw=1)
for label,y,value,color in[('A',.77,.13,teal),('B',.69,.08,teal),('C',.61,-.05,'#AE5A46')]:
    text(.95,y,label,12,color=muted,fontweight='bold')
    ax.add_patch(FancyBboxPatch((min(.79,.79+value),y-.016),abs(value),.032,boxstyle='round,pad=.001,rounding_size=.011',facecolor=color,edgecolor='none'))
text(.79,.55,'0',9,color=muted)
text(.84,.49,'Signed carrier scores',14,fontweight='bold')
text(.84,.44,'Model-conditioned · illustrative',10,color=muted)
ax.plot([.06,.94],[.35,.35],color=line,lw=1)

for x,value,label in[(.20,'23.30×','Median CPU speedup\n60-community execution benchmark'),(.50,'318','Exact conditional real games\n8, 12 and 14 carriers'),(.80,'18','Complete real-game audits\nHigh-budget estimated references')]:
    text(x,.235,value,34,color=teal,fontweight='bold')
    text(x,.125,label,10.5,color=muted,linespacing=1.5)
for x in[.35,.65]:ax.plot([x,x],[.10,.29],color=line,lw=.8)

out=ROOT/'graphical_abstract';out.mkdir(exist_ok=True)
for ext in ['png','svg','pdf']:fig.savefig(out/('GA.'+ext),dpi=600,facecolor=fig.get_facecolor())
plt.close(fig)
(out/'GA_source_note.json').write_text(json.dumps({'schematic':'Illustrative carrier scores, not empirical species identities or measured biological activities.','speedup_source':'revision/out/compression_60_current.csv','exact_games_source':'revision/out/exact: 216 eight-carrier, 51 twelve-carrier and 51 fourteen-carrier cases','complete_games_source':'revision/out/full: 18 estimated-reference audit objects','ratio':'1100:560','dpi':600,'note':'New vector summary for the major revision; no inference or fitting is performed.'},indent=2),encoding='utf-8')
print('Built current graphical abstract.')
>>>>>>> b632070c7337c619fd48ebcaa45c2d003e6b6c54
