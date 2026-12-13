"""Build a standalone (non-traffic, non-Nanite) body; never modify the source vehicle."""
import unreal as u
src='/Game/Vehicle/vehCar_vehicle07/Mesh/SM_vehCar_vehicle07'
dst='/Game/SceneDressing/SpawnJunctionPair/SM_JunctionSedanBody'
e=u.EditorAssetLibrary
m=e.load_asset(dst) if e.does_asset_exist(dst) else e.duplicate_asset(src,dst)
assert m
s=u.get_editor_subsystem(u.StaticMeshEditorSubsystem) or u.get_default_object(u.StaticMeshEditorSubsystem)
n=s.get_nanite_settings(m)
u.log_warning('SEDAN_DIAG '+str((str(n),s.get_collision_complexity(m),s.get_simple_collision_count(m),m.get_num_sections(0))))
n.set_editor_property('enabled',False)
s.set_nanite_settings(m,n,True)
for i in range(m.get_num_sections(0)):
    if not s.is_section_collision_enabled(m,0,i):
        s.enable_section_collision(m,True,0,i)
if s.get_convex_collision_count(m)==0:
    assert s.add_simple_collisions(m,u.ScriptCollisionShapeType.NDOP26)>=0
assert e.save_loaded_asset(m,False)
u.log_warning('SEDAN_BODY_BUILT')
