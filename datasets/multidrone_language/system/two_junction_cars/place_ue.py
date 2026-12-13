"""Initial provisioning only. Then run cargo/fit.py to fit the matching box trailer
and center the complete rig; finish with verify_ue.py. No map-wide save. Mutable
existing installations use cargo/fit.py directly (preserves the two actor GUIDs)."""
import math
import unreal as u

# Vehicle intersections in Big_City_53_6_global_intersection_traffic.
# 0x11F has four roads; 0x4BD is a direct, reciprocal connection.
ROWS = [
    ('Junction_RedSedan', 'vehCar_vehicle07', -69397., -17949., 'Red', (.78,.008,.012)),
    ('Junction_WhiteTruck', 'vehTruck_vehicle08', -77015., -21831., 'White', (.88,.88,.88)),
]
FOLDER = '/Game/SceneDressing/SpawnJunctionPair'
V = u.Vector
level = u.get_editor_subsystem(u.LevelEditorSubsystem)
assert level.load_level('/Game/Map/Big_City_LVL')
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
wp = u.WorldPartitionBlueprintLibrary
save = u.EditorLoadingAndSavingUtils
sub = u.get_engine_subsystem(u.SubobjectDataSubsystem)
lib = u.SubobjectDataBlueprintFunctionLibrary
packages = []
labels = {row[0] for row in ROWS}
assert not any(str(d.label) in labels for d in wp.get_actor_descs()), 'Pair already placed; refusing duplicates'
for label, tag, x,y, paint_name, rgb in ROWS:
    # Run visibility/build_body.py first when provisioning a fresh project.
    # The traffic sedan's unmodified body rendered only its separate glass in the picker.
    body = u.load_asset(FOLDER+'/SM_JunctionSedanBody' if label=='Junction_RedSedan'
                        else f'/Game/Vehicle/{tag}/Mesh/SM_{tag}')
    glass = u.load_asset(f'/Game/Vehicle/{tag}/Mesh/Transparent/SM_All_Trans_{tag}')
    assert body and glass
    matname = 'M_Junction'+paint_name
    path = FOLDER+'/'+matname
    mat = u.load_asset(path) if u.EditorAssetLibrary.does_asset_exist(path) else None
    if not mat:
        mat = u.AssetToolsHelpers.get_asset_tools().create_asset(matname,FOLDER,u.Material,u.MaterialFactoryNew())
        edit=u.MaterialEditingLibrary
        tint=edit.create_material_expression(mat,u.MaterialExpressionConstant3Vector)
        tint.set_editor_property('constant',u.LinearColor(*rgb,1.))
        assert edit.connect_material_property(tint,'',u.MaterialProperty.MP_BASE_COLOR)
        for prop,value in [(u.MaterialProperty.MP_METALLIC,.24),(u.MaterialProperty.MP_ROUGHNESS,.27)]:
            f=edit.create_material_expression(mat,u.MaterialExpressionConstant)
            f.set_editor_property('r',value)
            assert edit.connect_material_property(f,'',prop)
        edit.recompile_material(mat)
        packages.append(mat.get_package())
    # Street-surface elevation supplied by this intersection's vehicle point cloud
    # (the generic editor fallback floor at z=0 is beneath the asphalt).
    pos = V(x,y,70.-body.get_bounding_box().min.z)
    yaw = math.degrees(math.atan2(3882,7618))
    a = actors.spawn_actor_from_class(u.StaticMeshActor,pos,u.Rotator(yaw=yaw))
    a.set_actor_label(label)
    c = a.static_mesh_component
    c.set_static_mesh(body)
    index=c.get_material_index('veh_carPaint')
    assert index>=0
    c.set_material(index,mat)
    handles = sub.k2_gather_subobject_data_for_instance(a)
    root = next(h for h in handles if lib.get_object(lib.get_data(h)) == c)
    h,reason = sub.add_new_subobject(u.AddNewSubobjectParams(parent_handle=root,new_class=u.StaticMeshComponent))
    g = lib.get_object(lib.get_data(h))
    assert g, str(reason)
    g.set_static_mesh(glass)
    g.set_relative_transform(u.Transform(),False,False)
    g.set_collision_enabled(u.CollisionEnabled.NO_COLLISION)
    a.set_actor_location_and_rotation(pos,u.Rotator(yaw=yaw),False,True)
    pkg = a.get_package()
    assert pkg.get_name().startswith('/Game/__ExternalActors__/Map/Big_City_LVL/'), pkg.get_name()
    packages.append(pkg)
    u.log_warning('PAIR '+str((label,pkg.get_name(),str(pos),body.get_name(),mat.get_name())))
assert save.save_packages(packages,False)
u.log_warning('PAIR_SAVED')
