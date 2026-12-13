"""Refit the existing tractor in place; the trailer and its lamps are components."""
import math
import unreal as u

F='/Game/SceneDressing/SpawnJunctionPair/'
P='/Game/Vehicle/{0}/Mesh/SM_{0}'
e=u.EditorAssetLibrary
s=u.get_editor_subsystem(u.StaticMeshEditorSubsystem) or u.get_default_object(u.StaticMeshEditorSubsystem)
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
assert level.load_level('/Game/Map/Big_City_LVL')
wp=u.WorldPartitionBlueprintLibrary
row,=[d for d in wp.get_actor_descs() if str(d.label)=='Junction_WhiteTruck']
wp.load_actors([row.guid])
a,=[v for v in u.get_editor_subsystem(u.EditorActorSubsystem).get_all_level_actors() if v.get_actor_label()=='Junction_WhiteTruck']
pkg=a.get_package()
# The unique label above identifies the truck even when a new GUID is assigned.
assert pkg.get_name().startswith('/Game/__ExternalActors__/Map/Big_City_LVL/')
cab=a.static_mesh_component
assert cab.static_mesh.get_name() in ('SM_vehTruck_vehicle08','SM_JunctionTractor')
def solid(tag,name):
    dst=F+name
    m=e.load_asset(dst) if e.does_asset_exist(dst) else e.duplicate_asset(P.format(tag),dst)
    assert m
    n=s.get_nanite_settings(m)
    if n.enabled:
        n.set_editor_property('enabled',False)
        s.set_nanite_settings(m,n,True)
    if not s.get_convex_collision_count(m):
        assert s.add_simple_collisions(m,u.ScriptCollisionShapeType.NDOP26)>=0
    assert e.save_loaded_asset(m,False)
    return m
tractor=solid('vehTruck_vehicle08','SM_JunctionTractor')
box=solid('vehTruck_trailer01','SM_JunctionBoxTrailer')
lamps=e.load_asset(P.format('vehTruck_trailer01')+'_Trans')
white=e.load_asset(F+'M_JunctionWhite')
assert lamps and white
sub=u.get_engine_subsystem(u.SubobjectDataSubsystem)
lib=u.SubobjectDataBlueprintFunctionLibrary
def child(mesh,z,solid):
    comps=[c for c in a.get_components_by_class(u.StaticMeshComponent) if c.static_mesh==mesh]
    if comps:
        c,=comps
    else:
        handles=sub.k2_gather_subobject_data_for_instance(a)
        root=next(h for h in handles if lib.get_object(lib.get_data(h))==cab)
        h,reason=sub.add_new_subobject(u.AddNewSubobjectParams(parent_handle=root,new_class=u.StaticMeshComponent))
        c=lib.get_object(lib.get_data(h))
        assert c, str(reason)
    c.modify();c.set_static_mesh(mesh)
    c.set_relative_transform(u.Transform(location=[0,0,z]),False,False)
    c.set_collision_profile_name('BlockAll' if solid else 'NoCollision')
    return c
def paint(comp):
    slot=comp.get_material_index('veh_carPaint')
    assert slot>=0
    comp.set_material(slot,white)
a.modify();cab.modify();cab.set_static_mesh(tractor);paint(cab)
tb=tractor.get_bounding_box();bb=box.get_bounding_box()
# Factory matching pair: both meshes authored in tractor coordinates (+X front).
dz=tb.min.z-bb.min.z
cargo=child(box,dz,True);paint(cargo)
child(lamps,dz,False)
yaw=math.atan2(3882,7618)
mx=(min(tb.min.x,bb.min.x)+max(tb.max.x,bb.max.x))/2
my=(min(tb.min.y,bb.min.y)+max(tb.max.y,bb.max.y))/2
p=u.Vector(-77015-mx*math.cos(yaw)+my*math.sin(yaw),-21831-mx*math.sin(yaw)-my*math.cos(yaw),70-tb.min.z)
a.set_actor_location_and_rotation(p,u.Rotator(yaw=math.degrees(yaw)),False,True)
assert (a.get_actor_location()-p).length()<.01
assert u.EditorLoadingAndSavingUtils.save_packages([pkg],False)
u.log_warning('CARGO_FITTED '+str(p))
