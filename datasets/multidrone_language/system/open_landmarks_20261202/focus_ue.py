"""Use the isolated game's mobile player viewpoint as a WP streaming source."""
import unreal as u,json,traceback
from pathlib import Path
d=Path(__file__).resolve().parent
r=json.loads((d/'probe-request.json').read_text())
try:
    w=u.find_object(None,'/Game/Map/Big_City_LVL.Big_City_LVL')
    pc=u.GameplayStatics.get_player_controller(w,0)
    eye=u.Vector(*r['view'])
    cams=u.GameplayStatics.get_all_actors_of_class(w,u.CameraActor)
    cam=min(cams,key=lambda a:(a.get_actor_location()-eye).length())
    assert (cam.get_actor_location()-eye).length()<3,(cam.get_actor_location(),eye)
    pc.set_view_target_with_blend(cam)
    (d/'focus.json').write_text(json.dumps([r['id'],cam.get_name()]))
except Exception:(d/'focus.json').write_text(json.dumps([r['id'],traceback.format_exc()]))
