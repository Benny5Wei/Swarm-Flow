import math,io,socket,sys,time,json
from pathlib import Path
from PIL import Image
import cosysairsim as a
d=Path(__file__).resolve().parent
for _ in range(130):
    try:
        with socket.create_connection(('127.0.0.1',41581),1):break
    except OSError:time.sleep(2)
else:raise RuntimeError('isolated preview not ready')
c=a.MultirotorClient(port=41581,timeout_value=120);assert c.ping()
def photo(label,cam,target,fov,wait=1):
    x,y,z=cam;dx,dy,dz=(b-v for b,v in zip(target,cam)); t=math.atan2(dz,math.hypot(dx,dy))/2;h=math.atan2(dy,dx)/2
    q=a.Quaternionr(-math.sin(h)*math.sin(t),math.cos(h)*math.sin(t),math.sin(h)*math.cos(t),math.cos(h)*math.cos(t))
    c.simSetCameraPose('overview',a.Pose(a.Vector3r(x/100,y/100,-z/100),q),vehicle_name='Drone1')
    c.simSetCameraFov('overview',fov,vehicle_name='Drone1')
    req=[a.ImageRequest('overview',a.ImageType.Scene,False,True)]
    for _ in range(4):
        img=c.simGetImages(req,vehicle_name='Drone1')[0]
        time.sleep(wait)
    Image.open(io.BytesIO(img.image_data_uint8)).convert('RGB').save(d/(label+'.jpg'),quality=92)
if sys.argv[1]=='survey':
    time.sleep(10);assert c.simRunConsoleCommand('py '+str(d/'grid_ue.py'))
    photo('district',[-70500,-19400,30100],[-70500,-19400,70],85,2)
elif sys.argv[1]=='scout':
    for i,(x,y) in enumerate([(-61900,-19400),(-71000,-20900),(-77000,-30000),(-78500,-35000),(-65300,-12800)]):
        photo('scout'+str(i),[x,y,7300],[x,y,70],82,1.2)
else:
    import uuid
    results=[]
    for r in json.loads((d/'points.json').read_text()):
        x,y,z=r['view']
        c.simSetCameraPose('overview',a.Pose(a.Vector3r(x/100,y/100,-z/100),a.Quaternionr(0,0,0,1)),vehicle_name='Drone1')
        (d/'probe-request.json').write_text(json.dumps(r))
        assert c.simRunConsoleCommand('py '+str(d/'focus_ue.py'))
        time.sleep(5)
        for attempt in range(5):
            r['nonce']=uuid.uuid4().hex
            (d/'probe-request.json').write_text(json.dumps(r))
            assert c.simRunConsoleCommand('py '+str(d/'check_ue.py'))
            out=d/('test-'+r['nonce']+'.json')
            for _ in range(90):
                if out.is_file() and out.stat().st_size:break
                time.sleep(.5)
            chk=json.loads(out.read_text())[0]
            if chk.get('hits'):break
            time.sleep(3)
        assert chk.get('hits'), (r,chk,(d/'focus.json').read_text())
        results.append(chk);(d/'checked.json').write_text(json.dumps(results,indent=2))
        photo(r['id'],chk['view'],chk['hits'][0],75,2)
