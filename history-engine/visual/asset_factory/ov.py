import bpy,mathutils
bpy.ops.wm.open_mainfile(filepath="/home/user/mvk-proof/sample.blend")
sc=bpy.data.scenes["VillageKit"]; co=sc.camera
def shot(c,scale,out):
    co.data.ortho_scale=scale; d=mathutils.Vector((0,0,-1)); d.rotate(co.rotation_euler); co.location=mathutils.Vector(c)-d*200
    sc.render.filepath=out; bpy.ops.render.render(write_still=True,scene=sc.name)
shot((52,-24,0),150,"/home/user/mvk-proof/overview.png")
sc.render.resolution_x=1200; sc.render.resolution_y=800
shot((112,-14,3),40,"/home/user/mvk-proof/trees.png")
