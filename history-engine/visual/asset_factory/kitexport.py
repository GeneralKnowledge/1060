import bpy, math, mathutils
bpy.ops.wm.open_mainfile(filepath="/home/user/mvk-proof/sample.blend")
names=["hovel_cruck","hovel_hip","hovel_leanto","longhouse","pigsty","sheepfold","smithy","inn","watermill","granary","barn","chapel","tower_house","windmill"]
keep={"hovel_cruck","hovel_hip","hovel_leanto","longhouse","smithy","inn","granary","barn"}
sc=bpy.data.scenes["VillageKit"]; coll=bpy.data.collections["Sample"]
objs=[o for o in bpy.data.objects if coll in o.users_collection or any(c in o.users_collection for c in coll.children_recursive)]
origins={n:mathutils.Vector(((i%5)*24.0,(i//5)*-24.0,0)) for i,n in enumerate(names)}
groups={n:[] for n in names}; trees={}
for o in objs:
    if o.parent is not None and o.parent in objs: continue
    if o.name.startswith("tree_"): trees[o.name[5:]]=o; continue
    p=o.matrix_world.translation
    n=min(names,key=lambda k:(p.xy-origins[k].xy).length); groups[n].append(o)
out=bpy.data.collections.new("Export"); sc.collection.children.link(out)
roots=[]
for n in keep:
    e=bpy.data.objects.new("kit_"+n,None); e.location=origins[n]; out.objects.link(e); roots.append(e)
    bpy.context.view_layer.update()
    for o in groups[n]:
        mw=o.matrix_world.copy(); o.parent=e; o.matrix_parent_inverse=e.matrix_world.inverted()
    e.location=(0,0,0)
for k,o in trees.items():
    e=bpy.data.objects.new("kit_"+k.replace("SM_VK_","").lower(),None); out.objects.link(e); roots.append(e)
    o.parent=e; o.location=(0,0,0)
bpy.context.view_layer.update()
# shrink textures
for im in bpy.data.images:
    if im.size[0]>256 and im.has_data if hasattr(im,"has_data") else im.size[0]>256:
        try: im.scale(256,256)
        except Exception: pass
sel=set()
def walk(o):
    sel.add(o); [walk(c) for c in o.children]
for r in roots: walk(r)
for o in bpy.data.objects: o.select_set(o in sel)
bpy.ops.export_scene.gltf(filepath="/home/user/mvk-proof/kit.glb",use_selection=True,export_apply=True,export_image_format="JPEG",export_jpeg_quality=80)
print("roots",[r.name for r in roots],{n:len(groups[n]) for n in keep})
