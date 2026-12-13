"""Decode all frames and audit PTS; produces one validation contact sheet, not frame folders."""
import av,csv,json,sys,math
from pathlib import Path
from PIL import Image,ImageDraw
base = Path(__file__).resolve().parents[2] / 'system/validation'
ident=sys.argv[1]
p=base/'console-integration/staging'/ident
if not p.is_dir():
 matches=list((base/'console-integration/runs').glob('*/'+ident))
 if len(matches)!=1: raise ValueError('Validation sample not found')
 p=matches[0]
out=base/'console-browser/media-audit';out.mkdir(parents=True,exist_ok=True)
q=json.loads((p/'quality_report.json').read_text());r={'id':ident,'streams':{}}
for video in sorted(p.glob('video/*/video.mp4')):
 name=video.parent.name;times=[];tiles=[]
 with av.open(str(video)) as v:
  total=v.streams.video[0].frames
  chosen={0,total//5,total*2//5,total*3//5,total*4//5,total-1}
  for i,f in enumerate(v.decode(video=0)):
   times.append(float(f.pts*f.time_base))
   if name=='overview' and i in chosen:
    tile=f.to_image().resize((640,360));tiles.append((tile,times[-1]))
 n=len(times);gaps=[b-a for a,b in zip(times,times[1:])]
 assert n==q['streams'][name]['frames']
 assert min(gaps)>0 and max(gaps)<.03434
 r['streams'][name]={'decoded_frames':n,'max_pts_gap_s':max(gaps),'fps':(n-1)/(times[-1]-times[0]),'all_frames_decoded':True}
 if tiles:
  sheet=Image.new('RGB',(1280,3*392),'#16202d');d=ImageDraw.Draw(sheet)
  for i,(tile,t) in enumerate(tiles):
   x=(i%2)*640;y=(i//2)*392;sheet.paste(tile,(x,y));d.text((x+8,y+367),f'{ident}   simulation {t:.3f}s',fill='white')
  sheet.save(out/f'{ident}-overview-contact-sheet.jpg',quality=94)
 print(name,n,flush=True)
with (p/'trajectory/all_drones.csv').open() as f:rows=list(csv.DictReader(f))
r['trajectory']={}
for name in q['final_landing']:
 rr=[a for a in rows if a['drone_id']==name];first,last=rr[0],rr[-1]
 r['trajectory'][name]={'frames':len(rr),'delta_xyz_m':[float(last[k])-float(first[k]) for k in ['x_ned_m','y_ned_m','z_ned_m']],'max_relative_altitude_m':float(first['z_ned_m'])-min(float(a['z_ned_m']) for a in rr),'final_speed_mps':math.sqrt(sum(float(last[k])**2 for k in ['vx_mps','vy_mps','vz_mps']))}
r['pass']=True
(out/f'{ident}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
print(out/f'{ident}.json',flush=True)
