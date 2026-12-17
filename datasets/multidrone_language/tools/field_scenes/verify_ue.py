"""Run only inside the paused UE game. Verify collision positives as well as clear space."""
import json
from pathlib import Path
import traceback

import unreal as u

REQUEST = None


def inspect(key, package):
    world = u.find_object(None,package+'.'+package.rsplit('/',1)[1])
    actors = u.GameplayStatics.get_all_actors_of_class(world,u.StaticMeshActor)
    terrain, = [a for a in actors if a.get_actor_label()==key.title()+'Terrain']
    origin = terrain.get_actor_location()
    def trace(start,end,radius=0):
        args = (u.TraceTypeQuery.ECC_VISIBILITY,False,[],u.DrawDebugTrace.NONE,False)
        a,b = [origin+u.Vector(*(v*100 for v in p)) for p in (start,end)]
        if radius:
            hit = u.SystemLibrary.sphere_trace_single(world,a,b,radius*100,*args)
        else:
            hit = u.SystemLibrary.line_trace_single(world,a,b,*args)
        obj = hit.to_dict().get('hit_actor') if hit else None
        return obj.get_actor_label() if obj else None

    x,y = {'canyon': (48,2), 'forest': (46,14), 'coast': (54,-7)}[key]
    # Positive controls for both kinds of trace prevent a missing physics scene
    # from appearing to be an unobstructed corridor.
    ground = trace((6,0,3),(6,0,-3))
    landmark = trace((x,y,85),(x,y,0),.3)
    corridor = [trace((0,d,5),(8,d,5),.8) for d in (-3,0,3)]
    result = dict(world=world.get_path_name(),static_mesh_actors=len(actors),ground=ground,
                  landmark=landmark,corridor_hits=corridor)
    if key=='forest':
        trees = [a for a in actors if a.get_actor_label().startswith('Oak')]
        tree = min(trees,key=lambda a:(a.get_actor_location()-origin).length())
        p = (tree.get_actor_location()-origin)/100
        result.update(oaks=len(trees),trunk=trace((p.x-2,p.y,p.z+2),(p.x+2,p.y,p.z+2),.2))
    if key=='canyon':
        result['arch_hits'] = [trace((38,d,6),(58,d,6),.8) for d in (-3,0,3)]
    return result


if REQUEST:
    key, package, path = REQUEST
    try:
        result = inspect(key,package)
    except Exception:
        result = {'error':traceback.format_exc()}
    temp = Path(path).with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(path)
