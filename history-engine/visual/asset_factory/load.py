import bpy, glob, os
ROOT="/home/user/mvk-work/MedievalVillageKit"
def load_texts():
    for p in glob.glob(os.path.join(ROOT,"src","**","*.*"),recursive=True):
        if p.endswith((".py",".json")) and "__pycache__" not in p:
            n=os.path.splitext(os.path.basename(p))[0]
            t=bpy.data.texts.get(n) or bpy.data.texts.new(n)
            t.from_string(open(p,encoding="utf-8-sig").read().replace("\r\n","\n"))
def ns():
    load_texts(); g={}
    exec(bpy.data.texts["vk_kit"].as_string(),g)
    return g["vk_kit_ns"]()
