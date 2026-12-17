"""UE editor commandlet. Distances in metres, Z up, rotations in degrees."""
import os
from pathlib import Path
import sys
from functools import lru_cache
from math import cos, sin, pi, radians, degrees, sqrt, atan2, hypot
from random import Random

import unreal as u

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = HERE.parents[1] / 'system/field_scenes'
BASE = '/Game/SwarmFlow/Field'
TOOLS = u.AssetToolsHelpers.get_asset_tools()
ASSETS = u.EditorAssetLibrary
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
EDIT = u.MaterialEditingLibrary
PROPS = u.MaterialProperty


def save(asset):
    if not ASSETS.save_loaded_asset(asset, False):
        raise RuntimeError('Cannot save ' + asset.get_path_name())
    return asset


@lru_cache(None)
def texture(name, normal=False):
    path = WORK / 'textures' / (name + ('_nor_dx' if normal else '_diff') + '_1k.jpg')
    package = BASE + '/Textures/' + path.stem
    if ASSETS.does_asset_exist(package):
        return ASSETS.load_asset(package)
    task = u.AssetImportTask()
    task.set_editor_properties(dict(filename=str(path), destination_path=BASE+'/Textures', automated=True,
                                    save=False, replace_existing=False))
    TOOLS.import_asset_tasks([task])
    tex, = task.get_objects()
    tex.set_editor_properties(dict(srgb=not normal, compression_settings=(u.TextureCompressionSettings.TC_NORMALMAP
                              if normal else u.TextureCompressionSettings.TC_DEFAULT)))
    return save(tex)


@lru_cache(None)
def material(name, tint, surface=None, second=None, roughness=.84):
    """Use the terrain's vertex red channel to blend two PBR surfaces."""
    folder, key = BASE+'/Materials', 'M_'+name
    if ASSETS.does_asset_exist(folder+'/'+key):
        result = ASSETS.load_asset(folder+'/'+key)
        EDIT.delete_all_material_expressions(result)
    else:
        result = TOOLS.create_asset(key, folder, u.Material, u.MaterialFactoryNew())

    def node(cls, x, y, **props):
        obj = EDIT.create_material_expression(result, cls, x, y)
        if props:
            obj.set_editor_properties(props)
        return obj

    def link(src, dst, pin, output=''):
        if not EDIT.connect_material_expressions(src, output, dst, pin):
            raise ValueError((name, pin, output))

    def connect(expr, prop):
        if not EDIT.connect_material_property(expr, '', prop):
            raise ValueError((name,prop))

    def sample(key, normal, offset):
        return node(u.MaterialExpressionTextureSample, -1150, offset, texture=texture(key, normal),
                    sampler_type=u.MaterialSamplerType.SAMPLERTYPE_NORMAL if normal else u.MaterialSamplerType.SAMPLERTYPE_COLOR)

    color = node(u.MaterialExpressionConstant3Vector, -490, -190, constant=u.LinearColor(*tint, 1.))
    if surface:
        if second:
            mix = node(u.MaterialExpressionVertexColor, -880, 15)
        for normal, y in [(False, -450), (True, 220)]:
            data = sample(surface, normal, y)
            if second:
                other = sample(second, normal, y+270)
                blend = node(u.MaterialExpressionLinearInterpolate, -650, y)
                link(data, blend, 'A')
                link(other, blend, 'B')
                link(mix, blend, 'Alpha', 'R')
                data = blend
            if normal:
                connect(data, PROPS.MP_NORMAL)
            else:
                product = node(u.MaterialExpressionMultiply, -270, -300)
                link(data, product, 'A')
                link(color, product, 'B')
                color = product
    connect(color, PROPS.MP_BASE_COLOR)
    connect(node(u.MaterialExpressionConstant,-280,80,r=roughness), PROPS.MP_ROUGHNESS)
    EDIT.recompile_material(result)
    return save(result)


def vec(x, y, z):
    return u.Vector(x*100, y*100, z*100)


def spawn(cls, p, rotation=(0,0,0)):
    return ACTORS.spawn_actor_from_class(cls, vec(*p), u.Rotator(*rotation))


def mesh_actor(label, mesh, p, scale=(1,1,1), mat=None, rot=(0,0,0), collision=True):
    actor = spawn(u.StaticMeshActor, p, rot)
    actor.set_actor_label(label)
    comp = actor.static_mesh_component
    comp.set_static_mesh(mesh)
    actor.set_actor_scale3d(u.Vector(*scale))
    if mat:
        comp.set_material(0, mat)
    if not collision:
        actor.set_actor_enable_collision(False)
    return actor


@lru_cache(None)
def basic(shape):
    return u.load_asset('/Engine/BasicShapes/'+shape)


def box(label, p, size, mat, rot=(0,0,0)):
    return mesh_actor(label, basic('Cube'), p, size, mat, rot)


def beam(label, start, end, width, mat, cylinder=False):
    dx,dy,dz = [b-a for a,b in zip(start,end)]
    center = [(a+b)/2 for a,b in zip(start,end)]
    return mesh_actor(label, basic('Cylinder' if cylinder else 'Cube'), center,
                      (width,width,sqrt(dx*dx+dy*dy+dz*dz)), mat,
                      (0, degrees(atan2(dz,hypot(dx,dy)))-90, degrees(atan2(dy,dx))))


def geometry(key, vertices, triangles, uv, colors=None):
    """Save regular static meshes. The game needs no procedural runtime plugin."""
    buffers = u.GeometryScriptSimpleMeshBuffers()
    buffers.vertices = [vec(*p) for p in vertices]
    buffers.triangles = [u.IntVector(*t) for t in triangles]
    buffers.uv0 = [u.Vector2D(*v) for v in uv]
    if colors is not None:
        buffers.vertex_colors = [u.LinearColor(c,c,c,1) for c in colors]
    dyn = u.DynamicMesh()
    u.GeometryScript_MeshEdits.append_buffers_to_mesh(dyn,buffers)
    u.GeometryScript_Normals.set_per_vertex_normals(dyn)
    path = BASE+'/Meshes/SM_'+key
    if ASSETS.does_asset_exist(path):
        asset = ASSETS.load_asset(path)
        opts = u.GeometryScriptCopyMeshToAssetOptions(enable_recompute_normals=False, enable_recompute_tangents=True)
        _, status = u.GeometryScript_AssetUtils.copy_mesh_to_static_mesh(dyn,asset,opts,u.GeometryScriptMeshWriteLOD())
    else:
        opts = u.GeometryScriptCreateNewStaticMeshAssetOptions(enable_collision=True, enable_nanite=False,
                    enable_recompute_normals=False, enable_recompute_tangents=True,
                    collision_mode=u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        asset, status = u.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(dyn,path,opts)
    if status != u.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Cannot build ' + key)
    return save(asset)


def grid(w, h):
    for i in range(h-1):
        for j in range(w-1):
            a = i*w+j
            yield (a, a+w, a+1)
            yield (a+1, a+w, a+w+1)


def clamp(v):
    return min(1.,max(0.,v))


def smooth(t):
    f = clamp(t)
    return f*f*(3-2*f)


def terrain(name, height, blend, mat, tile):
    # Dense near the launch area. Beyond 120 m a progressively coarser horizon.
    axis = [i + max(0,abs(i)-120)**2 * (.063 if i>0 else -.063) for i in range(-215,216)]
    xyz, uv, colors = [], [], []
    for y in axis:
        for x in axis:
            z = height(x,y)
            xyz.append((x,y,z))
            uv.append(((x+.42*z+.29*sin(y*.31))/tile, (y+.23*z+.47*cos(x*.33))/tile))
            colors.append(clamp(blend(x,y)))
    mesh = geometry(name,xyz,grid(len(axis),len(axis)),uv,colors)
    mesh_actor(name+'Terrain',mesh,(0,0,0),mat=mat)


def atmosphere(pitch, yaw, fog):
    spawn(u.PlayerStart,(0,0,1))
    sun = spawn(u.DirectionalLight, (0,0,100), (0,pitch,yaw))
    light = sun.get_component_by_class(u.DirectionalLightComponent)
    light.set_mobility(u.ComponentMobility.MOVABLE)
    light.set_editor_properties(dict(intensity=3.7, atmosphere_sun_light=True,
        dynamic_shadow_distance_movable_light=29000, dynamic_shadow_cascades=4,
        light_source_angle=1.3, use_temperature=True, temperature=6550.))
    spawn(u.SkyAtmosphere,(0,0,0))
    spawn(u.VolumetricCloud,(0,0,0))
    sky = spawn(u.SkyLight,(0,0,50)).get_component_by_class(u.SkyLightComponent)
    sky.set_mobility(u.ComponentMobility.MOVABLE)
    sky.set_editor_properties(dict(real_time_capture=True, intensity=1.12))
    haze = spawn(u.ExponentialHeightFog,(0,0,0)).get_component_by_class(u.ExponentialHeightFogComponent)
    haze.set_editor_properties(dict(fog_density=fog, fog_height_falloff=.08, start_distance=2000.))



def crag(name, seed, mesa=False):
    """Build an irregular boulder or a stratified sandstone buttress."""
    rng = Random(seed)
    n, levels = (46,38) if mesa else (21,11)
    phases = [rng.uniform(-pi,pi) for _ in range(4)]
    vertices, uv = [], []
    for j in range(levels+1):
        t = j/levels
        band = rng.uniform(-.04,.04)+.022*sin(t*69+phases[1])
        r = (1.1-.29*t-.11*smooth((t-.85)*11) if mesa else sqrt(max(0,1-(2*t-1)**2)))
        if j==levels or j==0:
            r = .001
        for i in range(n+1):
            a = 2*pi*(i%n)/n
            ridge = sum(sin(a*f+ph+t*1.9*cos(ph))*.28/(k+2) for k,(f,ph) in enumerate(zip([3,5,8,13],phases)))
            d = r*(1+ridge+band+.025*sin(17*a+t*53))
            z = t-.2 + t*.05*sin(2*a+phases[0])*r + (.012*sin(7*a+phases[2])*r if mesa else 0)
            vertices.append((d*cos(a)+.09*t,d*sin(a),z))
            uv.append((i/n*(8 if mesa else 2),-t*(3.2 if mesa else 1)))
    return geometry(name, vertices, grid(n+1,levels+1), uv)


def stones(name, rng, mat, height, locations):
    models = [crag(name+str(i), 73+i) for i in range(3)]
    for x,y,r in locations:
        mesh_actor('Boulder',rng.choice(models),(x,y,height(x,y)-.09*r),
                   (r,r*rng.uniform(.56,1.2),r*rng.uniform(.6,1.65)),mat,(0,0,rng.uniform(-180,180)))


def undergrowth(name, rng, height, sites, tint):
    # Batches of narrow, bent blades. No collision on grass.
    vertices, faces, uv = [], [], []
    for x,y in sites:
        z = height(x,y)-.05
        h = rng.uniform(.19,.6)
        for _ in range(18):
            a = rng.random()*2*pi
            cx,cy = cos(a),sin(a)
            r = rng.random()*.35
            px,py = x+r*cx,y+r*cy
            w = rng.uniform(.014,.044)
            b = len(vertices)
            vertices.extend([(px-w*cy,py+w*cx,z),(px+w*cy,py-w*cx,z),
                             (px+.16*cx,py+.16*cy,z+h*rng.uniform(.6,1.2))])
            faces.append((b,b+1,b+2))
            uv.extend([(0,0),(1,0),(.5,1)])
    mesh = geometry(name,vertices,faces,uv)
    mesh_actor(name,mesh,(0,0,0),mat=material(name,tint),collision=False)


def forest():
    rng = Random(1627)
    atmosphere(-34, -52, .019)
    def path(x):
        return 10*sin(x*.057) * smooth((x-15)/30)
    def height(x,y):
        r = hypot(x,y)
        rise = smooth((r-25)/100)
        return (rise*(8+6*cos(x/21)*sin(y/24)+2.3*sin(.19*x)*cos(.1*y))+
                smooth((r-140)/245)*(39+19*sin(x*.035)+17*cos(y*.027)+4*sin((x-y)*.12)))
    def grass(x,y):
        return smooth((abs(y-path(x))+.45*cos(x)-1.4)*.6)*(.90+.12*cos(x*.19)*sin(y*.44))
    terrain('Forest', height, grass, material('Glade',(.36,.68,.44),'forest_floor','aerial_grass_rock'),4.7)
    oak = u.load_asset('/Game/ArchVis/SampleScene/Tree/HillTree_02')
    radius = oak.get_bounds().box_extent
    u.log('Field oak half extent cm = '+str(radius))
    for i in range(1210):
        x,y = rng.uniform(-178,178),rng.uniform(-178,178)
        if (-24<x<36 and abs(y)<18) or abs(y-path(x))<7 or hypot(x-46,y-14)<13:
            continue
        s = rng.uniform(9,25)*50/radius.z
        mesh_actor('Oak',oak,(x,y,height(x,y)-.32), (s,s,s*rng.uniform(.85,1.18)),rot=(0,0,rng.uniform(-180,180)))
    def sites(n,margin):
        for _ in range(n):
            x,y = rng.uniform(-42,96),rng.uniform(-58,58)
            if (abs(y-path(x)) > margin and not (-13<x<26 and abs(y)<15) and
                    hypot(x-46,y-14)>8 and abs(y-(x/3))>3):
                yield x,y
    stones('Granite',rng,material('Granite',(.73,.84,.72),'seaside_rock'),height,
           [(x,y,rng.uniform(.4,3.7)) for x,y in sites(150,7)])
    undergrowth('Woodland',rng,height,sites(2700,2),(.065,.126,.022))
    timber = material('Timber',(.83,.62,.47),'wood_planks')
    roof = material('Vermilion',(.55,.048,.013))
    dark = material('Slate',(.045,.061,.066))
    x,y = 46,14
    z = height(x,y)
    for dx in [-2.6,2.6]:
        for dy in [-2.6,2.6]:
            beam('Support',(x+dx,y+dy,z-1.8),(x+dx,y+dy,z+12),.32,timber)
        for a in [1,-1]:
            beam('Brace',(x+dx,y+a*2.6,z),(x+dx,y-a*2.6,z+10),.20,timber)
            beam('Brace',(x+a*2.6,y+dx,z),(x-a*2.6,y+dx,z+10),.20,timber)
    for j in range(6):
        # Stairs on the sheltered side, visible in oblique aerial views.
        zz = z+j*1.68
        side = 1 if j%2 else -1
        for k in range(8):
            box('Stair',(x+side*(1.84-k*.52),y+side*.5,zz+k*.21),( .56,.97,.12),timber)
        box('Landing',(x-side*2.36,y,zz+1.68),(.65,2,.16),timber)
    for direction in [-1,1]:
        for idx in range(11):
            px,py = 9+3.2*idx,direction*(8.7+.40*sin(idx)) + path(9+3.2*idx)
            base = height(px,py)
            if abs(px-x)<7 and abs(py-y)<8: continue
            beam('TrailPost',(px,py,base-.12),(px,py,base+1.25),.18,timber,True)
            if idx>0:
                for h in [.53,1.03]:
                    beam('Fence',(px,py,base+h),(last[0],last[1],last[2]+h),.135,timber)
            last = px,py,base
    box('Deck',(x,y,z+10),(8,8,.35),timber)
    box('Lookout',(x,y,z+10.65),(5,5,1.2),timber)
    box('Glass',(x,y,z+12),(4.99,4.99,1.5),dark)
    for sign in [-1,1]:
        box('Roof',(x,y+sign*1.63,z+13.4),(7,3.7,.22),roof,(sign*22,0,0))
        for j in [-3.7,3.7]:
            box('Railing',(x+j,y,z+11.2),(.11,7.5,.11),timber)
            box('Railing',(x,y+j,z+11.2),(7.5,.11,.11),timber)
        for j in range(-3,4):
            box('Baluster',(x+sign*3.7,y+j,z+10.64),(.09,.09,1.2),timber)
            box('Baluster',(x+j,y+sign*3.7,z+10.64),(.09,.09,1.2),timber)
        for j in [-2.4,-.8,.8,2.4]:
            box('Frame',(x+sign*2.45,y+j,z+12),(.15,.15,1.7),timber)
            box('Frame',(x+j,y+sign*2.45,z+12),(.15,.15,1.7),timber)



def canyon():
    rng = Random(4621)
    atmosphere(-29, -47, .022)
    def river(x):
        return 14*sin((x-37)*.048)*smooth((abs(x)-10)/58)
    def height(x,y):
        d = abs(y-river(x))
        r = hypot(x,y)
        dry = .46*sin(x*.31+y*.14)+.22*cos(y*.4-x*.19)+.07*sin(x+cos(y))
        bank = smooth((d-12)/26)*(5+dry*2+3*cos(x*.093))
        ridge = smooth((r-150)/200)*(48+21*cos(x*.046)+16*cos(y*.022))
        return smooth((r-22)/12)*(bank+dry+ridge+smooth((d-30)/65)*20)
    terrain('Canyon',height,lambda x,y:smooth((abs(y-river(x))+.9*cos(x*.29)-4)/17),
            material('Wash',(.94,.76,.61),'red_sand','rock_face'),7.2)
    sandstone = material('Strata',(.92,.75,.65),'cliff_side')
    oxide = material('Oxide',(.8,.51,.36),'rock_face')
    mesas = [crag('Buttress'+str(i),843+i,True) for i in range(4)]
    for side in (-1,1):
        for layer in range(3):
            for i in range(-9,15):
                x = i*16+rng.uniform(-5,5)
                r = rng.uniform(9,19)+layer*5
                y = river(x)+side*(23+layer*24+r+rng.uniform(-5,8))
                height_m = rng.uniform(19,52)+layer*17
                mesh_actor('Buttress',rng.choice(mesas),(x,y,height(x,y)-2),
                           (r*1.28,r,height_m),rng.choice([sandstone,sandstone,oxide]),(0,0,rng.uniform(-15,15)))
    # A continuous elliptical rock bridge across the dry wash. The opening is
    # real geometry with triangle collision, leaving the inner passage clear.
    points, uvs = [], []
    for j in range(101):
        t = (j/100*1.24-.12)*pi
        bulky = 1+1.04*abs(cos(t))**3+.09*sin(t*23)+.055*cos(40*t)
        for i in range(41):
            a = (i%40)/40*2*pi
            radius = bulky*(1+.09*sin(5*a+3*t)+.055*cos(9*a+5*t)+.055*sin(13*a-17*t))
            x = 3*cos(t*3)+5.6*radius*cos(a)
            y = (17+4*radius*sin(a))*cos(t)
            z = (19+3.4*radius*sin(a))*sin(t)+.45*sin(x*1.2)+1.6*cos(t*2)
            points.append((x,y,z))
            uvs.append((i/40*4,j/100*7))
    mesh_actor('StoneArch',geometry('StoneArch',points,grid(41,101),uvs),(48,2,0),mat=sandstone)
    for x,y in [(47,-17),(51,18),(119,-12),(132,22),(-67,21),(-71,-13)]:
        mesh_actor('Pillar',rng.choice(mesas),(x,y,-1),(10,8,rng.uniform(23,47)),sandstone)
    locations = []
    for _ in range(500):
        x = rng.uniform(-100,165)
        y = river(x)+rng.choice([-1,1])*rng.uniform(9,46)
        if not (-18<x<28 and abs(y)<18):
            locations.append((x,y,rng.uniform(.24,1.7)*min(3,abs(y-river(x))/12)))
    stones('Scree',rng,oxide,height,locations)
    undergrowth('Scrub',rng,height,[(x,y) for x,y,_ in locations],(.145,.105,.018))


def coast():
    rng = Random(8143)
    atmosphere(-32, 54, .014)
    def shore(x):
        return -38+22*sin(.031*x)+4*sin(.11*x)
    def height(x,y):
        d = y-shore(x)
        land = smooth((d+8)/21)
        hummocks = (2.8*sin(x*.064)*cos(y*.088)+1.5*cos(.08*x+.13*y)+.34*sin(.36*x+.2*y))
        return -5+land*(5+smooth((hypot(x,y)-24)/36)*(hummocks+smooth((d-39)/88)*(12+7*sin(x*.069))
                    +smooth((d-125)/176)*(48+19*cos(x*.042)+11*sin(y*.023))))
    def grass(x,y):
        track = 5+11*sin(x*.036)
        return smooth((y-shore(x)-10)/8)*smooth((abs(y-track)+.55*sin(x)-1.6)/2)
    terrain('Coast',height,grass,material('Dunes',(.61,.8,.53),'aerial_beach_01','grass_ground'),8)
    points,uvs = [],[]
    def sample_axis(i):
        return i+max(0,abs(i)-98)**2*(.12 if i>0 else -.12)
    for j in range(-228,50):
        y = sample_axis(j)
        for i in range(-190,191):
            x = sample_axis(i)
            z = .07*sin(1.09*x+1.5*y)+.12*cos(.97*y+.29*x)+.07*sin(y*3.1+.42*sin(x*1.6))
            points.append((x,y,z))
            uvs.append((x/13,y/7))
    ocean = geometry('Sea',points,grid(381,278),uvs)
    mesh_actor('Sea',ocean,(0,0,-2.5),mat=material('Atlantic',(.014,.136,.20),roughness=.24))
    basalt = material('Basalt',(.57,.62,.62),'seaside_rock')
    stones('Shore',rng,basalt,height,[(x,shore(x)+rng.uniform(-3,9),rng.uniform(.6,3.3))
                    for x in [rng.uniform(-130,197) for _ in range(165)]])
    chalk = material('Chalk',(.76,.78,.76),roughness=.48)
    red = material('SignalRed',(.69,.022,.012),roughness=.48)
    steel = material('Steel',(.035,.061,.074),roughness=.36)
    glass = material('Lantern',(.88,.53,.12),roughness=.18)
    def cylinder(label,x,y,z,r,h,mat):
        mesh_actor(label,basic('Cylinder'),(x,y,z+h/2),(2*r,2*r,h),mat)
    # Cylindrical lighthouse with gallery, lantern room and an independent roof.
    x,y = 54,-7
    z = height(x,y)
    cylinder('Base',x,y,z-2,4.25,2.65,basalt)
    for k in range(5):
        cylinder('BeaconTower',x,y,z+.65+k*3.65,3.2-k*.16,3.65,[chalk,red][k%2])
    for k in range(4):
        box('TowerWindow',(x-3.15+k*.16,y,z+2.4+k*3.65),(.16,.81,1.52),steel)
    z += 18.9
    cylinder('Gallery',x,y,z,3.8,.46,steel)
    cylinder('Lantern',x,y,z+.46,2.1,2.45,glass)
    cylinder('Eaves',x,y,z+2.9,2.52,.28,steel)
    mesh_actor('LanternRoof',basic('Cone'),(x,y,z+3.98),(5.25,5.25,1.72),red)
    cylinder('Finial',x,y,z+4.65,.10,1.63,steel)
    for i in range(20):
        def ring(k,r,h):
            a = k*pi/10
            return x+r*cos(a),y+r*sin(a),z+h
        beam('Rail',ring(i,3.57,.41),ring(i,3.57,1.55),.066,steel,True)
        for h in (.98,1.55):
            beam('Rail',ring(i,3.57,h),ring(i+1,3.57,h),.066,steel,True)
        if not i%2:
            beam('Frame',ring(i,2.10,.41),ring(i,2.10,3),.14,steel)
    # Closed, tapered blade with a swept tip. Static for repeatable imagery.
    points,uvs = [],[]
    for i,(r,w,offset) in enumerate([(0,.39,0),(2,.46,0),(5,1.18,.38),(12,.78,.26),(20,.25,-.43),(21,.06,-.68)]):
        for j in range(13):
            a = 2*pi*j/12
            points.append((min(.38,w*.52)*cos(a),offset+w*sin(a),r))
            uvs.append((j/12,i/5))
    blade = geometry('Blade',points,grid(13,6),uvs)
    for x,y in [(47,34),(88,14),(85,73),(139,42),(147,104),(198,14),(210,64),
                (236,-24),(-42,44),(-114,26),(-68,103),(18,114)]:
        z = height(x,y)
        cylinder('Footing',x,y,z-2,3.4,2.7,basalt)
        cylinder('Mast',x,y,z,1.03,34,mat=chalk)
        cylinder('Stripe',x,y,z+2.2,1.05,.52,red)
        box('Nacelle',(x,y,z+34),(5.3,2.6,2.5),chalk)
        mesh_actor('RotorHub',basic('Sphere'),(x-3.2,y,z+34),(3.5,3.5,3.5),chalk)
        phase = rng.uniform(-15,85)
        for k in range(3):
            mesh_actor('Blade',blade,(x-3.2,y,z+34),mat=chalk,rot=(phase+k*120,0,0))
    undergrowth('DuneGrass',rng,height,[(x,y) for x,y in [(rng.uniform(-67,116),rng.uniform(-20,70))
                for _ in range(2400)] if grass(x,y)>.8 and hypot(x,y)>19],(.17,.22,.06))

for key in os.environ['FIELD_MAPS'].split(','):
    world = u.EditorLoadingAndSavingUtils.new_blank_map(False)
    {'forest':forest,'canyon':canyon,'coast':coast}[key]()
    package = BASE+'/'+key.title()
    if not u.EditorLoadingAndSavingUtils.save_map(world,package):
        raise RuntimeError('Cannot save '+package)
    u.log('Saved field map '+package)
