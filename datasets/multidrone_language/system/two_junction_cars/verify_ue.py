"""Independent disk reload: verify body, glass, paint, location and pair count."""
import json, math
from pathlib import Path
import unreal as u
assert u.get_editor_subsystem(u.LevelEditorSubsystem).load_level('/Game/Map/Big_City_LVL')
expected = {'Junction_RedSedan': ('vehCar_vehicle07',-69397,-17949,(.78,.008,.012)),
            'Junction_WhiteTruck': ('vehTruck_vehicle08',-77015,-21831,(.88,.88,.88))}
wp=u.WorldPartitionBlueprintLibrary
rows=[d for d in wp.get_actor_descs() if str(d.label) in expected]
assert sorted(str(d.label) for d in rows)==sorted(expected)
wp.load_actors([d.guid for d in rows])
out=[]
for a in u.get_editor_subsystem(u.EditorActorSubsystem).get_all_level_actors():
    name=a.get_actor_label()
    if name not in expected: continue
    tag,x,y,color=expected[name]
    c=a.static_mesh_component
    pos=a.get_actor_location()
    geometry={}
    if name=='Junction_RedSedan':
        assert abs(pos.x-x)<.1 and abs(pos.y-y)<.1 and abs(pos.z-69.69244)<.01
        assert c.static_mesh.get_path_name()=='/Game/SceneDressing/SpawnJunctionPair/SM_JunctionSedanBody.SM_JunctionSedanBody'
        mesh_tools=u.get_editor_subsystem(u.StaticMeshEditorSubsystem) or u.get_default_object(u.StaticMeshEditorSubsystem)
        assert not mesh_tools.get_nanite_settings(c.static_mesh).enabled
        assert mesh_tools.get_convex_collision_count(c.static_mesh)>0  # 26-DOP hull
    else:
        meshes={cc.static_mesh.get_name():cc for cc in a.get_components_by_class(u.StaticMeshComponent) if cc.static_mesh}
        assert len(a.get_components_by_class(u.StaticMeshComponent))==4
        assert c.static_mesh.get_name()=='SM_JunctionTractor'
        cargo=meshes['SM_JunctionBoxTrailer']
        lamps=meshes['SM_vehTruck_trailer01_Trans']
        assert cargo.get_attach_parent()==c and lamps.get_attach_parent()==c
        assert cargo.get_material(cargo.get_material_index('veh_carPaint'))==c.get_material(c.get_material_index('veh_carPaint'))
        assert (cargo.get_world_location()-lamps.get_world_location()).length()<.1
        tools=u.get_editor_subsystem(u.StaticMeshEditorSubsystem) or u.get_default_object(u.StaticMeshEditorSubsystem)
        for part in (cargo,c):
            assert part.is_visible() and not tools.get_nanite_settings(part.static_mesh).enabled
            assert tools.get_convex_collision_count(part.static_mesh)>0
        nose=c.static_mesh.get_bounding_box()
        trailer=cargo.static_mesh.get_bounding_box()
        cp=cargo.get_relative_transform()
        assert abs(cp.translation.x)+abs(cp.translation.y)<.01
        assert abs(cp.rotation.w-1)<1e-6 and abs(cp.scale3d.x-1)<1e-6
        assert abs(pos.z+nose.min.z-70)<.1 and abs(pos.z+cp.translation.z+trailer.min.z-70)<.1
        mid=(nose.max.x+trailer.min.x)/2
        across=(max(nose.max.y,trailer.max.y)+min(nose.min.y,trailer.min.y))/2
        center=pos+a.get_actor_forward_vector()*mid+a.get_actor_right_vector()*across
        assert abs(a.get_actor_rotation().yaw-math.degrees(math.atan2(3882,7618)))<.001
        assert abs(center.x-x)<.1 and abs(center.y-y)<.1
        geometry=dict(trailer=cargo.static_mesh.get_name(),road_center_xy_cm=[center.x,center.y],
                      overall_length_m=(nose.max.x-trailer.min.x)/100)
    glas=[m for m in a.get_components_by_class(u.StaticMeshComponent) if m.static_mesh and m.static_mesh.get_name()=='SM_All_Trans_'+tag]
    assert len(glas)==1 and (glas[0].get_world_location()-pos).length()<.1
    rgb=u.MaterialEditingLibrary.get_material_property_input_node(c.get_material(c.get_material_index('veh_carPaint')),u.MaterialProperty.MP_BASE_COLOR).get_editor_property('constant')
    assert max(abs(i-j) for i,j in zip((rgb.r,rgb.g,rgb.b),color))<1e-5
    out.append(dict(label=name,body=c.static_mesh.get_name(),paint=[rgb.r,rgb.g,rgb.b],position_ue_cm=[pos.x,pos.y,pos.z],actor_package=a.get_package().get_name(),**geometry))
assert len(out)==2
Path(__file__).with_name('verified.json').write_text(json.dumps(out,indent=2))
u.log_warning('PAIR_VERIFIED')
