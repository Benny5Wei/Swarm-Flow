import math,json
from pathlib import Path
import unreal as u
d=Path(__file__).resolve().parent
rows=json.loads((d/'points.json').read_text())
assert u.get_editor_subsystem(u.LevelEditorSubsystem).load_level('/Game/Map/Big_City_LVL')
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
wp=u.WorldPartitionBlueprintLibrary
old=[v for v in wp.get_actor_descs() if str(v.label) in {r['label'] for r in rows}]
wp.load_actors([v.guid for v in old]) if old else None
s=u.get_editor_subsystem(u.StaticMeshEditorSubsystem) or u.get_default_object(u.StaticMeshEditorSubsystem)
pkgs=[]; out=[]
for r in rows:
    # Private geometry: static raster with its own collision, not a shared city-wide edit.
    dst='/Game/SceneDressing/OpenSurvey/SM_'+r['id']
    e=u.EditorAssetLibrary
    m=e.load_asset(dst) if e.does_asset_exist(dst) else e.duplicate_asset(r['asset'],dst)
    assert m
    n=s.get_nanite_settings(m)
    if n.enabled:n.set_editor_property('enabled',False);s.set_nanite_settings(m,n,True)
    if s.get_simple_collision_count(m)<=0: assert s.add_simple_collisions(m,u.ScriptCollisionShapeType.NDOP26)>=0
    assert e.save_loaded_asset(m,False)
    b=m.get_bounding_box(); k=r['scale'];x,y=r['xy'];vx,vy=r.get('placement_facing_xy',r['view'][:2])
    yaw=math.atan2(vy-y,vx-x) - (math.pi/2 if b.max.y-b.min.y<b.max.x-b.min.x else 0)
    cx=(b.min.x+b.max.x)*.5*k;cy=(b.min.y+b.max.y)*.5*k
    p=u.Vector(x-cx*math.cos(yaw)+cy*math.sin(yaw),y-cx*math.sin(yaw)-cy*math.cos(yaw),r['ground']-b.min.z*k)
    rot=u.Rotator(yaw=math.degrees(yaw))
    matches=[a for a in actors.get_all_level_actors() if a.get_actor_label()==r['label']]
    if matches:
        a,=matches;assert a.static_mesh_component.static_mesh==m
    else:a=actors.spawn_actor_from_class(u.StaticMeshActor,p,rot);a.set_actor_label(r['label'])
    a.modify();sc=a.static_mesh_component;sc.modify();sc.set_static_mesh(m);sc.set_collision_profile_name('BlockAll')
    a.set_editor_property("tags", list(dict.fromkeys([*a.tags, u.Name("NoFastGeo")])))  # preserve individual picker identity
    a.set_actor_scale3d(u.Vector(k,k,k));a.set_actor_location_and_rotation(p,rot,False,True)
    pkg=a.get_package();assert pkg.get_name().startswith('/Game/__ExternalActors__/Map/Big_City_LVL/')
    pkgs.append(pkg);out.append(dict(id=r['id'],pkg=pkg.get_name(),zmax=r['ground']+(b.max.z-b.min.z)*k,body_bounds=str(b)))
assert len(set(pkgs))==3 and u.EditorLoadingAndSavingUtils.save_packages(pkgs,False)
(d/'placed.json').write_text(json.dumps(out,indent=2));u.log_warning('OPEN_SURVEY_PLACED')
