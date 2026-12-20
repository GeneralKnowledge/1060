import bpy,traceback
bpy.ops.wm.open_mainfile(filepath="/home/user/mvk-proof/sample.blend")
g={}; exec(bpy.data.texts["vk_kit"].as_string(),g); ns=g["vk_kit_ns"]()
for t in ("vk_tex","vk_texgen","vk_tex2","vk_mat","vk_leafgen"): exec(bpy.data.texts[t].as_string(),ns)
try: P=ns["paint_leaf_atlas"](); ns["save_leaf_atlas"](P); print("ok leaves")
except Exception: traceback.print_exc()
if "T_VK_Leaves_H" not in bpy.data.images:
    try:
        for c in ns["LEAF_CELLS"]: ns["repaint_leaf_cell"](c,height=True)
        print("leaf heights painted")
    except Exception as e:
        print("leaf height fallback",e)
    if "T_VK_Leaves_H" not in bpy.data.images:
        im=bpy.data.images.new("T_VK_Leaves_H",64,64,is_data=True); im.pixels.foreach_set([0.5,0.5,0.5,1]*4096); im.use_fake_user=True
for fn in ("nature_materials","apply_pbr_all"):
    try: ns[fn](); print("ok",fn)
    except Exception: traceback.print_exc()
import time
sc=bpy.data.scenes["VillageKit"]
t=time.time(); sc.render.filepath="/home/user/mvk-proof/overview2.png"; bpy.ops.render.render(write_still=True,scene=sc.name); print("render",round(time.time()-t))
co=sc.camera; co.data.ortho_scale=55
import mathutils
d=mathutils.Vector((0,0,-1)); d.rotate(co.rotation_euler); co.location=mathutils.Vector((40,-10,0))-d*200
sc.render.filepath="/home/user/mvk-proof/closeup.png"; bpy.ops.render.render(write_still=True,scene=sc.name)
bpy.ops.wm.save_as_mainfile(filepath="/home/user/mvk-proof/sample.blend")
