import sys,time,re,inspect,traceback; sys.path.insert(0,"/home/user/mvk-proof")
import bpy, load
load.load_texts()
if "VillageKit" not in bpy.data.scenes: bpy.data.scenes.new("VillageKit")
bpy.context.window_scene if False else None
S=int(sys.argv[-1]) if sys.argv[-1].isdigit() else 256
g={}
for t in ("vk_tex","vk_texgen","vk_tex2","vk_leafgen"):
    try: exec(bpy.data.texts[t].as_string(),g)
    except Exception as e: print("EXEC FAIL",t,e)
ok=fail=0; t0=time.time()
for n,f in list(g.items()):
    if n.startswith("gen_") and callable(f):
        try:
            ps=inspect.signature(f).parameters
            if any(p.default is inspect._empty for p in ps.values()): continue
            kw={"S":S} if "S" in ps else {}
            f(**kw); ok+=1
        except Exception as e: fail+=1; print("GEN FAIL",n,type(e).__name__,str(e)[:120])
print("textures ok",ok,"fail",fail,round(time.time()-t0),"s; images",len(bpy.data.images))
stubs=[]
def with_stubs(fn):
  for i in range(600):
    try:
        return fn()
    except KeyError as e:
        m=re.search(r'key "([^"]+)" not found',str(e))
        if not m: traceback.print_exc(); raise
        k=m.group(1); stubs.append(k)
        if k.startswith(("T_","SM_")) or "_BC" in k or k.endswith(("_N","_H","_R","_AO","_BCA")):
            if k.startswith("SM_"):
                me=bpy.data.meshes.new(k); o=bpy.data.objects.new(k,me); bpy.context.scene.collection.objects.link(o)
            else:
                im=bpy.data.images.new(k,8,8); im.pixels.foreach_set([0.6,0.55,0.45,1.0]*64)
        elif k.startswith("M_"): bpy.data.materials.new(k)
        else: print("unknown key",k); traceback.print_exc(); raise
exec(bpy.data.texts["vk_kit"].as_string(),g)
ns=with_stubs(lambda: g["vk_kit_ns"]())
t0=time.time()
with_stubs(lambda: ns["full_rebuild"]())
print("full_rebuild",round(time.time()-t0),"s")
try: ns["rebuild_nature"](); print("nature ok")
except Exception as e: traceback.print_exc()
print("stubs",len(stubs),stubs)
print("objects",len(bpy.data.objects),"meshes",len(bpy.data.meshes))
for _i in bpy.data.images: _i.use_fake_user=True
for _m in bpy.data.materials: _m.use_fake_user=True
bpy.ops.wm.save_as_mainfile(filepath="/home/user/mvk-proof/boot.blend")
print("saved")
