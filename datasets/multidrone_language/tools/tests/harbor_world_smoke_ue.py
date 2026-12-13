"""Read-only UE smoke: after opening Big_City_LVL, run `py <this file>`."""
import unreal

world = unreal.find_object(None, '/Game/Map/Big_City_LVL.Big_City_LVL')
boats = unreal.GameplayStatics.get_all_actors_with_tag(world, 'CitySampleHarborBoat')
assert len({b.get_name() for b in boats}) == len(boats) == 36, len(boats)
for boat in boats:
    assert boat.get_actor_enable_collision() and boat.static_mesh_component.static_mesh
    loc = boat.get_actor_location()
    for exact in (False, True):
        hit = unreal.SystemLibrary.line_trace_single(world, loc+unreal.Vector(0,0,600), loc+unreal.Vector(0,0,90),
            unreal.TraceTypeQuery.ECC_VISIBILITY, exact, [], unreal.DrawDebugTrace.NONE, False)
        evidence = hit.to_dict() if hit else {}
        assert evidence.get('hit_actor') == boat, (boat.get_name(), loc, boat.get_actor_bounds(False), exact, evidence)
unreal.log('HARBOR_SMOKE_OK: 36 unique boats with visible mesh and visibility collision')
