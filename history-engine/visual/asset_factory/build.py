import sys,time,re,traceback,math; sys.path.insert(0,"/home/user/mvk-proof")
import bpy
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="/home/user/mvk-proof/boot.blend")
g={}; exec(bpy.data.texts["vk_kit"].as_string(),g); ns=g["vk_kit_ns"]()
for t in ("vk_tex","vk_texgen","vk_tex2","vk_mat"): exec(bpy.data.texts[t].as_string(),ns)
try:
    exec(bpy.data.texts["vk_leafgen"].as_string(),ns); P=ns["paint_leaf_atlas"](); ns["save_leaf_atlas"](P); print("ok leaves")
except Exception as e: print("FAIL leaves",type(e).__name__,str(e)[:150])
for fn in ("nature_materials","net_material","apply_pbr_all"):
    try: ns[fn](); print("ok",fn)
    except Exception as e: print("FAIL",fn,type(e).__name__,str(e)[:150])
try:
    exec(bpy.data.texts["vk_goods"].as_string(),ns); ns["gen_goods_atlas"](); print("ok goods")
except Exception as e: print("FAIL goods",type(e).__name__,str(e)[:150])
sc=bpy.data.scenes["VillageKit"]; bpy.context.window.scene=sc if bpy.context.window else None
coll=bpy.data.collections.new("Sample"); sc.collection.children.link(coll)
B=[("hovel_cruck",lambda o:ns["build_hovel"](coll,o,seed=1,variant="cruck")),
   ("hovel_hip",lambda o:ns["build_hovel"](coll,o,seed=2,variant="hip")),
   ("hovel_leanto",lambda o:ns["build_hovel"](coll,o,seed=3,variant="leanto")),
   ("longhouse",lambda o:ns["build_longhouse"](coll,o,seed=4)),
   ("pigsty",lambda o:ns["build_pigsty"](coll,o,seed=5)),
   ("sheepfold",lambda o:ns["build_sheepfold"](coll,o,seed=6)),
   ("smithy",lambda o:ns["build_smithy"](coll,o)),
   ("inn",lambda o:ns["build_inn"](coll,o)),
   ("watermill",lambda o:ns["build_watermill"](coll,o,seed=7,roof="Thatch")),
   ("granary",lambda o:ns["build_granary"](coll,o,seed=8)),
   ("barn",lambda o:ns["build_barn"](coll,o)),
   ("chapel",lambda o:ns["build_chapel"](coll,o,roof="Thatch",tower=False)),
   ("tower_house",lambda o:ns["build_tower_house"](coll,o,seed=9)),
   ("windmill",lambda o:ns["build_windmill"](coll,o))]
x=0; y=0; built=[]
for i,(n,f) in enumerate(B):
    o=Vector(((i%5)*24.0,(i//5)*-24.0,0))
    before=set(bpy.data.objects)
    try: f(o); built.append(n); print("built",n,len(set(bpy.data.objects)-before),"objs")
    except Exception as e: print("BUILD FAIL",n,type(e).__name__,str(e)[:160])
trees=[k for k in ("SM_VK_Tree_Oak_A","SM_VK_Tree_Oak_B","SM_VK_Tree_Birch","SM_VK_Tree_Apple","SM_VK_Tree_Pine_A","SM_VK_Bush_A") if k in bpy.data.objects]
for j,k in enumerate(trees):
    src=bpy.data.objects[k]; ob=bpy.data.objects.new("tree_"+k,src.data); ob.location=(110+(j%2)*10,-(j//2)*14,0); coll.objects.link(ob)
print("trees",trees)
objs=[o for o in bpy.data.objects if coll in o.users_collection or any(c in o.users_collection for c in coll.children_recursive)]
for ob in objs: ob.hide_render=False; ob.hide_viewport=False
print("sample objects",len(objs))
# ground
bpy.ops.mesh.primitive_plane_add(size=400,location=(50,-20,-0.02)); gp=bpy.context.active_object
gm=bpy.data.materials.new("Ground"); gm.use_nodes=True; gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value=(0.20,0.30,0.10,1); gp.data.materials.append(gm)
sc=bpy.data.scenes["VillageKit"]
for o in list(sc.collection.objects):
    if o.name.startswith("SM_"): o.hide_render=True
cam=bpy.data.cameras.new("Iso"); cam.type="ORTHO"; cam.ortho_scale=150
co=bpy.data.objects.new("Iso",cam); sc.collection.objects.link(co)
co.rotation_euler=(math.radians(60),0,math.radians(45)); 
import mathutils
d=mathutils.Vector((0,0,-1)); d.rotate(co.rotation_euler); co.location=mathutils.Vector((52,-24,0))-d*200
sc.camera=co
sun=bpy.data.lights.new("Sun","SUN"); sun.energy=4.0; so=bpy.data.objects.new("Sun",sun); so.rotation_euler=(math.radians(50),math.radians(10),math.radians(-30)); sc.collection.objects.link(so)
w=bpy.data.worlds.new("W"); w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(0.55,0.62,0.72,1); w.node_tree.nodes["Background"].inputs[1].default_value=0.8; sc.world=w
sc.render.engine="CYCLES"; sc.cycles.device="CPU"; sc.cycles.samples=24; sc.cycles.use_denoising=True
sc.render.resolution_x=1600; sc.render.resolution_y=1000; sc.render.filepath="/home/user/mvk-proof/overview.png"
sc.view_settings.view_transform="AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
bpy.ops.wm.save_as_mainfile(filepath="/home/user/mvk-proof/sample.blend")
t=time.time(); bpy.ops.render.render(write_still=True, scene=sc.name); print("render",round(time.time()-t),"s")
# glTF export of the sample
for o in bpy.data.objects: o.select_set(o in objs)
bpy.ops.export_scene.gltf(filepath="/home/user/mvk-proof/sample.glb",use_selection=True,export_apply=True)
print("glb ok")
