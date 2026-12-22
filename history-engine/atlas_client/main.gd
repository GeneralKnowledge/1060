extends Node3D
## Living atlas replay client. Reads data/world.json + data/months.json (python -m history_engine.atlas) and
## draws them. It never decides what happens: every change on screen comes from a month record or state.
## Renderer-only things (trees in a wood, crop colour, where someone stands inside a place) are labelled so.

const GROUND_COL := {"g": Color(0.34, 0.42, 0.20), "f": Color(0.25, 0.32, 0.15), "a": Color(0.40, 0.37, 0.22),
	"w": Color(0.27, 0.37, 0.38), "s": Color(0.42, 0.41, 0.26), "m": Color(0.45, 0.40, 0.29)}
const RELIEF := 45.0   # metres from the lowest to the highest generated ground (renderer's reading of height_u8)
const CAM_FOV := 30.0
const FIG_SCALE := 2.2   # people are drawn this many times life size (renderer-only, listed in Gaps)
const TREE_FAR := 1400.0   # camera size (m) above which single trees give way to canopy
const PAPER := Color(0.88, 0.83, 0.70)
const NOTABLE := ["raid", "livestock_stolen", "grain_raided", "robbed_on_road", "raid_repelled", "death", "left",
	"household_ended", "protection_offered", "protection_widened", "protection_ended", "possession_changed",
	"ownership_changed", "ruling", "hurt", "right_claimed", "office_filled", "entity_formed", "fortification_begun",
	"works_on_hall", "seat_fortified", "hall_shelters", "seat_held", "left_alone", "building_empty"]
const EVENT_COL := {"raid": Color(0.9, 0.2, 0.1), "livestock_stolen": Color(0.9, 0.3, 0.1), "grain_raided": Color(0.9, 0.3, 0.1),
	"robbed_on_road": Color(0.85, 0.1, 0.4), "raid_repelled": Color(0.2, 0.6, 0.9), "death": Color(0.1, 0.1, 0.1),
	"left": Color(0.5, 0.5, 0.5), "household_ended": Color(0.3, 0.3, 0.3)}

var world: Dictionary
var months: Dictionary
var u0 := 0
var u1 := 0
var unit := 0
var W := 6000.0
var H := 4500.0
var objs := {}            # id -> object dict
var nodes := {}           # id -> Node3D (buildings)
var hgt := PackedFloat32Array()   # ground height per terrain cell (m)
var hnx := 0
var hny := 0
var hcell := 25.0
var places: Array = []   # place objects (villages, the market), in export order
var house_of := {}   # household id -> house object id
var puff_tex: Texture2D
var detail_tex: Texture2D
var terrain_mat: ShaderMaterial
var field_mats: Array = []
var tree_mms: Array = []
var hedge_mesh: BoxMesh
var hedge_root: MultiMeshInstance3D
var hedges: Array = []
var smokes := {}
var season_month := -1
var forts := {}           # building id -> Node3D palisade (only from the simulation's fortification records)
var people := {}          # id -> person dict
var pnodes := {}          # id -> Node3D (seeded figure; in sprite mode an empty marker the sprite layer follows)
var tiers: PopulationTiers = null   # which representation draws each person (presentation only, tiers.gd)
var drawn := {}           # person id -> {pos, cloth, at, doing}: what every tier draws, worked out once per step
var sprites: SpritePeople = null   # --people=sprites: baked body sheets drawn by one MultiMesh (experimental)
var hh_kind := {}         # household id -> kind
var rec_index := {}       # record id -> [unit, record]
var followed_by := {}     # record id -> [record ids that cite it as a cause]
var heard_of := {}        # record id -> [[unit, pid, tag, belief]] first time each person's belief cites it
const OBSERVED_SOURCES := ["saw", "own experience of the watch"]
const REPORTED_SOURCES := ["gossip", "report"]
var kit: Node3D
var cam: Camera3D
var cam_target := Vector3.ZERO
var cam_size := 5200.0
var cam_yaw := PI / 4.0
var env_res: Environment
var playing := false
var play_acc := 0.0
var day_plans: Dictionary = {}   # "<week>:<day 0-6>" -> person -> the simulation's entries for that day (days.json)
var day := 0
var hour := 8.0
var daylight: Dictionary = {}    # "<week>:<day>" -> [sunrise, sunset] hours the simulation planned that day by
var sun_light: DirectionalLight3D
var glow: MultiMeshInstance3D    # hearths in houses whose people the day plans have at home after dark
var lit_houses := {}
const DAY_NAMES := ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
const HOURS_PER_SEC := [0.2, 0.75, 4.0]   # play speed inside a planned day: 1x is two real minutes a simulated day
var show_truth := false
var event_root: Node3D
var watch_root: Node3D
var ui_month: Label
var ui_caption: Label     # one quiet line summing up the hour from where the day plans put people
var ui_info: RichTextLabel
var ui_events: RichTextLabel
var ui_layer: CanvasLayer
var ui_top: PanelContainer
var ui_right: PanelContainer
var ui_bottom: PanelContainer
var ui_bar: HFlowContainer
var ui_play: Button
var ui_speed: Button
var ui_dev: Button
var ui_card_title: Label
var dev := false           # developer drawer: ids, provenance, truth layer, gaps
var menu := ""
var you := ""             # the life the viewer follows
var cam_follow := false   # the camera eases after the followed life until the viewer pans away
var speed := 0
var ui_scale := 1.0
var touches := {}             # touch index -> position (pinch and pan)
var press_at := Vector2.INF   # where the current left press / touch began (a tap selects, a drag pans)
var dragged := false
var covered_px := 0.0         # screen pixels hidden at the bottom by panels (the map centres in what is left)
var selected := ""
# reconstructed state at `unit`
var st_people := {}
var st_build := {}
var st_parcels := {}
var st_beliefs := {}      # pid -> {tag: belief}
var st_watches := []
var located := {}         # pid -> [where, basis, how]
var weeks: Dictionary = {}    # weeks.json (living region): residence every week, activity from records
var week := -1                # index into weeks["weeks"], or -1 when stepping by month
var week_count := 0
var week_first := {}          # unit -> first week index of that month
var args := {}


func P(x: float, y: float, h := 0.0) -> Vector3:
	## World position of layout point (x, y), standing h metres above the ground.
	return Vector3(x - W / 2.0, ground_h(x, y) + h, -(y - H / 2.0))


func ground_h(x: float, y: float) -> float:
	## Ground height (m) at layout point (x, y): world-generated height, bilinear between cells, held flat past the edge.
	if hgt.is_empty():
		return 0.0
	var fx := clampf(x / hcell - 0.5, 0.0, float(hnx - 1))
	var fy := clampf(y / hcell - 0.5, 0.0, float(hny - 1))
	var i := mini(int(fx), hnx - 2)
	var j := mini(int(fy), hny - 2)
	var tx := fx - i
	var ty := fy - j
	var a := lerpf(hgt[j * hnx + i], hgt[j * hnx + i + 1], tx)
	var b := lerpf(hgt[(j + 1) * hnx + i], hgt[(j + 1) * hnx + i + 1], tx)
	return lerpf(a, b, ty)


func ground_at(v: Vector3) -> float:
	## Ground height under a world position.
	return ground_h(v.x + W / 2.0, -v.z + H / 2.0)


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv: PackedStringArray = a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	if OS.has_feature("web"):     # the page's query string takes the same args: index.html?people=sprites&week=3
		var q := String(JavaScriptBridge.eval("window.location.search || ''")).trim_prefix("?")
		for a in q.split("&", false):
			var kv: PackedStringArray = a.uri_decode().split("=", true, 1)
			args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	var dd: String = "res://" + String(args.get("data", "data")) + "/"   # data = the village slice, data_region = the realm region
	world = JSON.parse_string(FileAccess.get_file_as_string(dd + "world.json"))
	months = JSON.parse_string(FileAccess.get_file_as_string(dd + "months.json"))["months"]
	if FileAccess.file_exists(dd + "weeks.json"):
		weeks = JSON.parse_string(FileAccess.get_file_as_string(dd + "weeks.json"))
		week_count = weeks["weeks"].size()
		for wk in weeks["weeks"]:
			if not week_first.has(int(wk["unit"])):
				week_first[int(wk["unit"])] = int(wk["index"])
	if FileAccess.file_exists(dd + "days.json"):
		var dj: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(dd + "days.json"))
		day_plans = dj.get("day_plans", {})
		daylight = dj.get("daylight", {})
	day = clampi(int(args.get("day", "0")), 0, 6)
	hour = clampf(float(args.get("hour", "8")), 0.0, 23.99)
	W = world["size"][0]
	H = world["size"][1]
	u0 = int(world["meta"]["units"][0])
	u1 = int(world["meta"]["units"][1])
	for o in world["objects"]:
		objs[o["id"]] = o
		if o["kind"] == "place":
			places.append(o["id"])
		if o["kind"] == "house" and o.has("household"):
			house_of[o["household"]] = o["id"]
	for p in world["people"]:
		people[p["id"]] = p
	for h in world["households"]:
		hh_kind[h["id"]] = h["kind"]
	_index()
	if args.get("people", "") == "sprites" and SpritePeople.available():
		sprites = SpritePeople.new()
		sprites.setup(people.size() + int(args.get("bench", "0")))
		_tag(sprites, "", "renderer-only: shared body sheets; each instance is one person, placed by the same rules")
		add_child(sprites)
	tiers = PopulationTiers.new()
	_tag(tiers, "", "representation tiers: presentation only, positions and cloth from the feed")
	add_child(tiers)
	kit = (load("res://kit/kit.glb") as PackedScene).instantiate()
	_light()
	_terrain()
	_ribbons()
	_parcels()
	_buildings()
	_trees()
	event_root = Node3D.new()
	add_child(event_root)
	watch_root = Node3D.new()
	add_child(watch_root)
	_camera()
	_ui()
	if week_count > 0:
		var start_u := u0 + (4 if places.size() == 1 else 30)     # one village: open in May, when the fields are green
		set_week(int(args["week"]) if args.has("week") else week_first.get(int(args.get("unit", str(start_u))), 0))
		if not args.has("hour") and daylight.has("%d:%d" % [week, day]):
			hour = float(daylight["%d:%d" % [week, day]][0]) - 0.75     # a planned day opens before sunrise
			_people()
			ui_month.text = _date_text()
	else:
		set_unit(int(args.get("unit", str(u0 + 30))))
	if args.has("view"):
		focus(args["view"])
	elif places.size() == 1:
		focus(places[0])
	if args.has("select"):
		select(args["select"])
		if args.has("follow") and people.has(args["select"]):
			you = args["select"]
			cam_follow = true
		if args.has("follow") and pnodes.has(args["select"]):
			cam_target = pnodes[args["select"]].position
		elif args.has("follow") and nodes.has(args["select"]):
			cam_target = nodes[args["select"]].position
	if args.has("you"):
		you = args["you"]
	if args.has("menu"):
		_menu(args["menu"])
	if args.has("tap"):
		await get_tree().process_frame
		var xy: PackedStringArray = String(args["tap"]).split(",")
		_pick(Vector2(float(xy[0]), float(xy[1])))
	if args.has("story"):
		story(args["story"])
	if args.has("size"):
		cam_size = float(args["size"])
		_place_camera()
	if args.has("bench"):
		await _bench(int(args["bench"]))
		return
	if args.has("audit"):
		await get_tree().process_frame
		var views := {}
		for v in ["region"] + places:
			focus(v)
			await get_tree().process_frame
			views[v] = audit()
		var f := FileAccess.open(args["audit"], FileAccess.WRITE)   # writes the audit report only, never world data
		f.store_string(JSON.stringify(views))
		f.close()
		if not args.has("shot"):
			get_tree().quit()
	if args.has("shot"):
		await get_tree().process_frame
		await get_tree().process_frame
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(args["shot"])
		get_tree().quit()


func _light() -> void:
	var sun := DirectionalLight3D.new()
	sun_light = sun
	sun.rotation_degrees = Vector3(-38, -42, 0)
	sun.light_color = Color(1.0, 0.92, 0.78)
	sun.light_energy = 0.75
	sun.shadow_enabled = true
	sun.shadow_opacity = 0.75
	sun.directional_shadow_max_distance = 900.0
	add_child(sun)
	var env := WorldEnvironment.new()
	var e := Environment.new()
	e.background_mode = Environment.BG_COLOR
	e.background_color = PAPER
	e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color = Color(0.66, 0.70, 0.80)
	e.ambient_light_energy = 0.35
	e.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	e.tonemap_exposure = 1.05
	e.fog_enabled = true                       # haze toward the horizon (renderer-only)
	e.fog_light_color = Color(0.84, 0.83, 0.78)
	e.fog_density = 0.00001
	env_res = e
	e.adjustment_enabled = true
	e.adjustment_saturation = 0.85
	e.adjustment_contrast = 1.04
	env.environment = e
	add_child(env)
	glow = MultiMeshInstance3D.new()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	var q := QuadMesh.new()
	q.size = Vector2(2.6, 1.9)
	var gm := StandardMaterial3D.new()
	gm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	gm.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
	gm.billboard_keep_scale = true
	gm.albedo_color = Color(1.0, 0.62, 0.25)
	q.material = gm
	mm.mesh = q
	glow.multimesh = mm
	_tag(glow, "", "hearth glow: drawn on houses whose people the simulation's day plan has at home after dark")
	add_child(glow)


func _daylight() -> void:
	## Light from the simulated day: the sun rises and sets at the hours the day plans were made with, and moves
	## from east to west through the south. Without a planned day the light stays the fixed afternoon light.
	var dl: Array = daylight.get("%d:%d" % [week, day], [])
	var e := env_res
	if dl.is_empty() or sun_light == null:
		return
	var rise: float = dl[0]
	var set_: float = dl[1]
	var t := (hour - rise) / maxf(set_ - rise, 0.1)                     # 0 at sunrise, 1 at sunset
	var peak := 12.0 + (set_ - rise - 8.0) * 5.0                         # highest the sun climbs that day, degrees
	var elev := sin(clampf(t, 0.0, 1.0) * PI) * peak
	var dusk := clampf(minf(hour - rise + 0.75, set_ + 0.75 - hour) / 1.5, 0.0, 1.0)   # 0 night, 1 day, twilight between
	sun_light.rotation_degrees = Vector3(-maxf(elev, 4.0), lerpf(100.0, -100.0, clampf(t, 0.0, 1.0)), 0)
	var low := 1.0 - clampf(elev / 25.0, 0.0, 1.0)
	sun_light.light_color = Color(1.0, 0.92, 0.78).lerp(Color(1.0, 0.62, 0.38), low)
	sun_light.light_energy = lerpf(0.10, 0.75, dusk)
	sun_light.shadow_opacity = lerpf(0.35, 0.75, clampf(elev / 30.0, 0.0, 1.0))   # a low sun's long shadows stay soft                    # night keeps a faint moonlight, so the map reads
	if dusk < 0.5:
		sun_light.light_color = Color(0.62, 0.70, 0.95)
		sun_light.rotation_degrees = Vector3(-50, 30, 0)
	e.ambient_light_color = Color(0.42, 0.48, 0.70).lerp(Color(0.66, 0.70, 0.80), dusk)
	e.ambient_light_energy = lerpf(0.55, 0.35, dusk)
	e.adjustment_brightness = lerpf(0.72, 1.0, dusk)
	e.adjustment_saturation = lerpf(0.45, 0.85, dusk)
	var mm := glow.multimesh
	var hs := lit_houses.keys() if dusk < 0.85 else []
	mm.instance_count = hs.size() * 2
	for i in hs.size():
		var o: Dictionary = objs[hs[i]]
		var b := Basis(Vector3.UP, float(o.get("angle", 0.0)))
		var d: float = float(o.get("size", [8, 5])[1]) * 0.5 + 0.6      # a doorway on each long side
		for k in 2:
			var p := P(o["pos"][0], o["pos"][1], 1.2) + b * Vector3(0, 0, d if k == 0 else -d)
			mm.set_instance_transform(i * 2 + k, Transform3D(Basis(), p))
	glow.visible = not hs.is_empty()

func _ground_mesh() -> ArrayMesh:
	## The ground as a height-field mesh: fine over the map, coarser in the margin the paper edge fades into.
	var xs := PackedFloat32Array()
	var ys := PackedFloat32Array()
	for axis in 2:
		var size := W if axis == 0 else H
		var arr := PackedFloat32Array()
		var n := hnx if axis == 0 else hny
		var v := -size * 0.35
		while v < -hcell:
			arr.append(v)
			v += 120.0
		for k in n:      # one vertex per terrain cell centre, so the mesh matches ground_h()
			arr.append((k + 0.5) * hcell)
		v = n * hcell + hcell
		while v < size * 1.35:
			arr.append(v)
			v += 120.0
		arr.append(size * 1.35)
		if axis == 0:
			xs = arr
		else:
			ys = arr
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var idx := PackedInt32Array()
	var cx := xs.size()
	for y in ys:
		for x in xs:
			var e := 2.0
			var nx := Vector3(ground_h(x - e, y) - ground_h(x + e, y), 2.0 * e, 0.0)
			var ny := Vector3(0.0, 2.0 * e, -(ground_h(x, y - e) - ground_h(x, y + e)))
			verts.append(P(x, y))
			norms.append((nx + ny).normalized())
	for j in ys.size() - 1:
		for i in cx - 1:
			var a := j * cx + i
			idx.append_array([a, a + cx, a + 1, a + 1, a + cx, a + cx + 1])
	var arrs := []
	arrs.resize(Mesh.ARRAY_MAX)
	arrs[Mesh.ARRAY_VERTEX] = verts
	arrs[Mesh.ARRAY_NORMAL] = norms
	arrs[Mesh.ARRAY_INDEX] = idx
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrs)
	return m


func _detail_tex() -> Texture2D:
	## Seamless value noise for close-up detail in every shader (renderer-only).
	if detail_tex == null:
		var n := FastNoiseLite.new()
		n.seed = 7
		n.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
		n.frequency = 0.02
		n.fractal_octaves = 4
		var img := n.get_seamless_image(256, 256)
		img.convert(Image.FORMAT_RGB8)
		img.generate_mipmaps()
		detail_tex = ImageTexture.create_from_image(img)
	return detail_tex


func _shader_mat(path: String) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = load(path)
	m.set_shader_parameter("detail", _detail_tex())
	return m


func _terrain() -> void:
	## Ground cells and height are world-generated; the blend, relief shading, detail and paper edge are the
	## renderer's (terrain.gdshader).
	var t: Dictionary = world["terrain"]
	var nx := int(t["nx"])
	var ny := int(t["ny"])
	var cell := float(t["cell"])
	var img := Image.create(nx, ny, false, Image.FORMAT_RGB8)
	var wood := Image.create(nx, ny, false, Image.FORMAT_L8)
	var rx := RegEx.new()
	rx.compile("([a-z])(\\d+)")
	for j in ny:
		var i := 0
		for m in rx.search_all(t["ground"][j]):
			var k := m.get_string(1)
			var c: Color = GROUND_COL.get(k, Color.MAGENTA)
			for q in int(m.get_string(2)):
				img.set_pixel(i, j, c)
				wood.set_pixel(i, j, Color(1, 1, 1) if k == "f" else Color(0, 0, 0))
				i += 1
	var hb := Marshalls.base64_to_raw(t["height_u8"])
	hnx = nx
	hny = ny
	hcell = cell
	hgt.resize(nx * ny)
	for k in nx * ny:
		hgt[k] = float(hb[k]) / 255.0 * RELIEF
	var shade := Image.create(nx, ny, false, Image.FORMAT_L8)
	var amp := 60.0
	var ldir := Vector3(-0.55, 0.65, 0.52).normalized()
	for j in ny:
		for i in nx:
			var h0 := float(hb[j * nx + i]) / 255.0 * amp
			var hx := float(hb[j * nx + mini(i + 1, nx - 1)]) / 255.0 * amp - float(hb[j * nx + maxi(i - 1, 0)]) / 255.0 * amp
			var hy := float(hb[mini(j + 1, ny - 1) * nx + i]) / 255.0 * amp - float(hb[maxi(j - 1, 0) * nx + i]) / 255.0 * amp
			# image row j is layout row j (y = j * cell, world z = -y), so the slope along z is -hy
			var nrm := Vector3(-hx / (2.0 * cell), 1.0, hy / (2.0 * cell)).normalized()
			var v := clampf(0.55 + 1.6 * (nrm.dot(ldir) - ldir.y) + 0.12 * (h0 / amp - 0.5), 0.0, 1.0)
			shade.set_pixel(i, j, Color(v, v, v))
	for im in [img, wood, shade]:
		im.resize(nx * 4, ny * 4, Image.INTERPOLATE_CUBIC)
	var mesh := _ground_mesh()
	var mat := _shader_mat("res://shaders/terrain.gdshader")
	mat.set_shader_parameter("ground_tex", ImageTexture.create_from_image(img))
	mat.set_shader_parameter("wood_tex", ImageTexture.create_from_image(wood))
	mat.set_shader_parameter("shade_tex", ImageTexture.create_from_image(shade))
	mat.set_shader_parameter("map_size", Vector2(W, H))
	mat.set_shader_parameter("paper", PAPER)
	terrain_mat = mat
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	_tag(mi, "atlas:terrain", "ground type per cell is world-generated; blending, relief shading, detail and the paper edge are renderer-only")
	add_child(mi)


func _strip(points: Array, width: float, mat: Material, h: float) -> MeshInstance3D:
	## A ribbon along a polyline with UVs: x across (0..1), y along (in widths), mitred at the joints.
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var pts: Array[Vector3] = []
	for k in points.size():
		var p: Array = points[k]
		if k > 0:      # extra points every ~10 m so the ribbon follows the ground between layout points
			var q: Array = points[k - 1]
			var d := Vector2(p[0] - q[0], p[1] - q[1]).length()
			var steps := int(d / 10.0)
			for s2 in range(1, steps):
				var t2 := float(s2) / steps
				pts.append(P(lerpf(q[0], p[0], t2), lerpf(q[1], p[1], t2), h))
		pts.append(P(p[0], p[1], h))
	var along := 0.0
	var prev_l := Vector3.ZERO
	var prev_r := Vector3.ZERO
	var prev_v := 0.0
	for i in range(pts.size()):
		var d := Vector3.ZERO
		if i > 0:
			d += (pts[i] - pts[i - 1]).normalized()
		if i < pts.size() - 1:
			d += (pts[i + 1] - pts[i]).normalized()
		d.y = 0.0
		d = d.normalized()
		var n := Vector3(-d.z, 0, d.x) * width / 2.0
		var l := pts[i] - n
		var r := pts[i] + n
		l.y = ground_at(l) + h
		r.y = ground_at(r) + h
		if i > 0:
			along += pts[i].distance_to(pts[i - 1]) / width
			st.set_normal(Vector3.UP)
			st.set_uv(Vector2(0, prev_v)); st.add_vertex(prev_l)
			st.set_uv(Vector2(0, along)); st.add_vertex(l)
			st.set_uv(Vector2(1, along)); st.add_vertex(r)
			st.set_uv(Vector2(0, prev_v)); st.add_vertex(prev_l)
			st.set_uv(Vector2(1, along)); st.add_vertex(r)
			st.set_uv(Vector2(1, prev_v)); st.add_vertex(prev_r)
		prev_l = l
		prev_r = r
		prev_v = along
	var mi := MeshInstance3D.new()
	mi.mesh = st.commit()
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


func _ribbons() -> void:
	for o in world["objects"]:
		if o["kind"] == "river":
			var bank := _shader_mat("res://shaders/strip.gdshader")
			bank.set_shader_parameter("col", Color(0.24, 0.34, 0.17))
			bank.set_shader_parameter("ruts", 0.0)
			bank.set_shader_parameter("soft", 0.75)
			_tag(_strip(o["points"], float(o["width"]) * 5.0, bank, 0.12), o["id"], "lush banks: renderer-only")
			_tag(_strip(o["points"], float(o["width"]), _shader_mat("res://shaders/water.gdshader"), 0.18), o["id"])
		elif o["kind"] == "road":
			var m := _shader_mat("res://shaders/strip.gdshader")
			var wild := float(o["wild"])
			m.set_shader_parameter("col", Color(0.60, 0.50, 0.36).lerp(Color(0.46, 0.42, 0.30), wild))
			m.set_shader_parameter("ruts", 1.0 - 0.6 * wild)
			_tag(_strip(o["points"], 7.0 - 3.0 * wild, m, 0.25), o["id"])


func _parcels() -> void:
	for o in world["objects"]:
		if o["kind"] != "parcel" and o["kind"] != "market_place":
			continue
		var c: Array = o["polygon"]
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		st.set_normal(Vector3.UP)
		var area := 0.0
		for i in range(c.size()):
			area += float(c[i][0]) * float(c[(i + 1) % c.size()][1]) - float(c[(i + 1) % c.size()][0]) * float(c[i][1])
		_quad_grid(st, c, area < 0.0, 0.35)
		var mi := MeshInstance3D.new()
		mi.mesh = st.commit()
		var tone := float(hash(o["id"]) % 100) / 100.0
		if o["kind"] == "market_place":
			var mm := _shader_mat("res://shaders/yard.gdshader")   # open trodden ground: no stalls are simulated
			mm.set_shader_parameter("col", Color(0.56, 0.47, 0.34))
			mm.set_shader_parameter("seed", tone * 5.0)
			mi.material_override = mm
			_market_cross(P((c[0][0] + c[2][0]) / 2.0, (c[0][1] + c[2][1]) / 2.0))
		else:
			var fm := _shader_mat("res://shaders/field.gdshader")
			var w0 := Vector2(c[0][0], c[0][1]).distance_to(Vector2(c[1][0], c[1][1]))
			fm.set_shader_parameter("rows", w0 / 2.5)
			fm.set_shader_parameter("tone", tone)
			field_mats.append(fm)
			mi.material_override = fm
			if not o.has("field"):
				_hedge(c)   # strips of an open field lie unhedged
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_tag(mi, o["id"], "crop rows and season colour are renderer-only; the parcel, holder and acres are simulated")
		add_child(mi)


func _quad_grid(st: SurfaceTool, c: Array, ccw: bool, lift: float) -> void:
	## A four-cornered layout polygon as a grid of small quads that follows the ground (UV 0..1 across it).
	var a := Vector2(c[0][0], c[0][1])
	var b := Vector2(c[1][0], c[1][1])
	var cc := Vector2(c[2][0], c[2][1])
	var d := Vector2(c[3][0], c[3][1])
	var nu := clampi(int(a.distance_to(b) / 12.0) + 1, 1, 40)
	var nv := clampi(int(a.distance_to(d) / 12.0) + 1, 1, 40)
	var order := [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]] if ccw else [[0, 0], [1, 1], [1, 0], [0, 0], [0, 1], [1, 1]]
	for i in nu:
		for j in nv:
			for o in order:
				var u := float(i + o[0]) / nu
				var v := float(j + o[1]) / nv
				var q := (a.lerp(b, u)).lerp(d.lerp(cc, u), v)
				st.set_uv(Vector2(u, v))
				st.add_vertex(P(q.x, q.y, lift))


func _market_cross(at: Vector3) -> void:
	## A stepped stone cross at the middle of the market ground, so the place reads as a market from afar.
	## Renderer-only: the simulation has a market place but no cross, stalls or goods laid out.
	var root := Node3D.new()
	root.position = at
	var stone := StandardMaterial3D.new()
	stone.albedo_color = Color(0.62, 0.60, 0.55)
	stone.roughness = 1.0
	var parts := [[Vector3(5.0, 0.5, 5.0), 0.25], [Vector3(3.6, 0.5, 3.6), 0.75], [Vector3(2.3, 0.5, 2.3), 1.25],
		[Vector3(0.7, 5.5, 0.7), 4.25], [Vector3(2.4, 0.6, 0.6), 6.2]]
	for pr in parts:
		var b := BoxMesh.new()
		b.size = pr[0]
		b.material = stone
		var mi := MeshInstance3D.new()
		mi.mesh = b
		mi.position = Vector3(0, pr[1], 0)
		root.add_child(mi)
	root.rotation.y = 0.6
	_tag(root, "", "renderer-only: market cross marking the market place (not simulated)")
	add_child(root)


func _hedge(c: Array) -> void:
	## Hedges along a field's edges: renderer-only, so they are drawn low and plain.
	if hedge_mesh == null:
		hedge_mesh = BoxMesh.new()
		hedge_mesh.size = Vector3(1, 1, 1)
		var hm := StandardMaterial3D.new()
		hm.albedo_color = Color(0.22, 0.32, 0.14)
		hm.roughness = 1.0
		hedge_mesh.material = hm
		hedge_root = MultiMeshInstance3D.new()
		_tag(hedge_root, "", "renderer-only: hedges along field edges")
		add_child(hedge_root)
	for i in range(c.size()):
		var a := P(c[i][0], c[i][1])
		var b := P(c[(i + 1) % c.size()][0], c[(i + 1) % c.size()][1])
		var mid := (a + b) / 2.0 + Vector3(0, 0.7, 0)
		var basis := Basis(Vector3.UP, atan2(-(b - a).z, (b - a).x)) * Basis.from_scale(Vector3(a.distance_to(b), 1.4, 1.3))
		hedges.append(Transform3D(basis, mid))


func _kit_name(o: Dictionary) -> String:
	var k: String = o.get("household_kind", "")
	if o["kind"] == "hall":
		return "kit_inn"
	if o["kind"] == "mill":
		return "kit_granary"      # stand-in until the kit has its watermill
	if o["kind"] == "store":
		return "kit_barn" if String(o["place"]) == "cheaping" else "kit_granary"
	if o["kind"] == "smithy" or k == "trade":
		return "kit_smithy"
	if k == "virgate":
		return "kit_longhouse"
	if k == "half_virgate":
		return "kit_hovel_hip"
	if k == "landless":
		return "kit_hovel_leanto"
	if k == "freehold":
		var w0 := float(o["size"][0])
		return "kit_longhouse" if w0 >= 12 else ("kit_hovel_cruck" if w0 >= 10 else "kit_hovel_hip")
	return ["kit_hovel_cruck", "kit_hovel_leanto", "kit_hovel_hip"][int(o.get("seed", 0)) % 3]


func _cbox(parent: Node3D, size: Vector3, at: Vector3, col: Color) -> void:
	var m := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	var mat := StandardMaterial3D.new()
	mat.albedo_color = col
	mat.roughness = 0.95
	b.material = mat
	m.mesh = b
	m.position = at
	parent.add_child(m)


func _roof(parent: Node3D, length: float, width: float, rise: float, at: Vector3, col: Color) -> void:
	var m := MeshInstance3D.new()
	var pr := PrismMesh.new()
	pr.size = Vector3(width, rise, length)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = col
	mat.roughness = 1.0
	pr.material = mat
	m.mesh = pr
	m.position = at
	m.rotation.y = PI / 2.0
	parent.add_child(m)


func _church_model() -> Node3D:
	# a small stone church: nave, lower chancel, west tower (renderer-only look; the kit has no church yet)
	var n := Node3D.new()
	var stone := Color(0.60, 0.56, 0.48)
	var roof := Color(0.36, 0.30, 0.25)
	_cbox(n, Vector3(14, 6, 8), Vector3(0, 3, 0), stone)
	_roof(n, 14, 8.6, 4.0, Vector3(0, 8, 0), roof)
	_cbox(n, Vector3(6, 4.5, 6), Vector3(10, 2.25, 0), stone)
	_roof(n, 6, 6.6, 3.0, Vector3(10, 6, 0), roof)
	_cbox(n, Vector3(5, 14, 5), Vector3(-9.5, 7, 0), stone.darkened(0.05))
	return n


func _buildings() -> void:
	for o in world["objects"]:
		if o["kind"] == "church":
			var c := _church_model()
			c.position = P(o["pos"][0], o["pos"][1])
			c.rotation.y = float(o.get("angle", 0.0))
			_tag(c, o["id"], "church model drawn by the renderer (renderer-only look)")
			add_child(c)
			nodes[o["id"]] = c
			continue
		if not o["kind"] in ["house", "hall", "store", "mill", "smithy"]:
			continue
		var src := kit.get_node_or_null(_kit_name(o))
		if src == null:
			continue
		var n: Node3D = src.duplicate()
		n.position = P(o["pos"][0], o["pos"][1])
		n.rotation.y = float(o["angle"])
		_tag(n, o["id"], "building model chosen by household kind (renderer-only look)")
		if o["kind"] == "house":
			_weather(n, int(o.get("seed", hash(o["id"]))))
		add_child(n)
		nodes[o["id"]] = n
		if o["kind"] == "house":
			_croft(o)
	_finish_hedges()


const THATCH_TINTS := [Color(1.0, 1.0, 1.0), Color(1.08, 1.0, 0.82), Color(0.78, 0.74, 0.66), Color(0.62, 0.60, 0.56)]
const WALL_TINTS := [Color(1.0, 1.0, 1.0), Color(0.92, 0.86, 0.74), Color(1.05, 0.98, 0.88)]
var weather_mats := {}


func _weather(n: Node3D, sd: int) -> void:
	## Each house gets its own thatch age, wall wash and a little size difference, chosen from its seed.
	## Renderer-only: the simulation does not track thatch or plaster.
	var rng := RandomNumberGenerator.new()
	rng.seed = sd
	var ti := rng.randi() % THATCH_TINTS.size()
	var wi := rng.randi() % WALL_TINTS.size()
	var k := rng.randf_range(0.92, 1.08)
	n.scale = Vector3(k, rng.randf_range(0.94, 1.06) * k, k)
	var stack: Array = [n]
	while stack.size() > 0:
		var c: Node = stack.pop_back()
		stack.append_array(c.get_children())
		if not c is MeshInstance3D:
			continue
		var mi := c as MeshInstance3D
		for si in mi.mesh.get_surface_count():
			var m := mi.mesh.surface_get_material(si) as StandardMaterial3D
			if m == null:
				continue
			var nm := m.resource_name
			var tint: Color
			var key := ""
			if "Thatch" in nm:
				tint = THATCH_TINTS[ti]
				key = "%s|t%d" % [nm, ti]
			elif "Daub" in nm or "Wattle" in nm or "Plaster" in nm:
				tint = WALL_TINTS[wi]
				key = "%s|w%d" % [nm, wi]
			else:
				continue
			if not weather_mats.has(key):
				var d := m.duplicate() as StandardMaterial3D
				d.albedo_color = m.albedo_color * tint
				weather_mats[key] = d
			mi.set_surface_override_material(si, weather_mats[key])


func _croft(o: Dictionary) -> void:
	## Trodden yard and a small kitchen garden behind each house. Both renderer-only: the simulation has no
	## gardens, so nothing grows or is eaten from them.
	_hedge([])
	var a := float(o["angle"])
	var at := P(o["pos"][0], o["pos"][1])
	var b := Basis(Vector3.UP, a)
	var sd := float(hash(o["id"]) % 997) / 97.0
	var yard := MeshInstance3D.new()
	var px := float(o["pos"][0])
	var py := float(o["pos"][1])
	var yst := SurfaceTool.new()
	yst.begin(Mesh.PRIMITIVE_TRIANGLES)
	yst.set_normal(Vector3.UP)
	_quad_grid(yst, [[px - 11, py + 11], [px + 11, py + 11], [px + 11, py - 11], [px - 11, py - 11]], true, 0.2)
	yard.mesh = yst.commit()
	var ym := _shader_mat("res://shaders/yard.gdshader")
	ym.set_shader_parameter("seed", sd)
	yard.material_override = ym
	yard.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_tag(yard, "", "renderer-only: trodden yard round a house")
	add_child(yard)
	var gw := 9.0 + fmod(sd, 1.0) * 4.0
	var gd := 7.0
	var off := b * Vector3(0, 0, -(8.0 + gd / 2.0))
	var corners := []
	for c in [Vector2(-gw, -gd), Vector2(gw, -gd), Vector2(gw, gd), Vector2(-gw, gd)]:
		var w := at + off + b * Vector3(c.x / 2.0, 0, c.y / 2.0)
		corners.append(w)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.UP)
	var lay := []
	for w in corners:
		lay.append([w.x + W / 2.0, -w.z + H / 2.0])
	_quad_grid(st, lay, true, 0.3)
	var g := MeshInstance3D.new()
	g.mesh = st.commit()
	var gm := _shader_mat("res://shaders/field.gdshader")
	gm.set_shader_parameter("rows", gw / 1.8)
	gm.set_shader_parameter("crop", Color(0.52, 0.56, 0.32))
	gm.set_shader_parameter("growth", 0.45)
	gm.set_shader_parameter("tone", fmod(sd, 1.0))
	gm.set_shader_parameter("soil", Color(0.42, 0.32, 0.22))
	g.material_override = gm
	g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_tag(g, "", "renderer-only: kitchen garden (not simulated)")
	add_child(g)


func _first_mesh(n: Node) -> MeshInstance3D:
	if n is MeshInstance3D:
		return n
	for c in n.get_children():
		var m := _first_mesh(c)
		if m:
			return m
	return null


func _add_prim(st: SurfaceTool, m: PrimitiveMesh, at: Vector3) -> void:
	## Copies a primitive into st with st's current colour (append_from keeps no colour).
	var a := m.get_mesh_arrays()
	var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var nr: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
	for i in a[Mesh.ARRAY_INDEX]:
		st.set_normal(nr[i])
		st.add_vertex(v[i] + at)


func _tree_meshes() -> Array:
	## Three low-poly tree shapes built here (renderer-only); colours come per instance.
	var out := []
	for kind in ["oak", "birch", "pine"]:
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var trunk := CylinderMesh.new()
		trunk.top_radius = 0.25 if kind != "oak" else 0.4
		trunk.bottom_radius = 0.4 if kind != "oak" else 0.6
		trunk.height = 4.0
		trunk.radial_segments = 5
		trunk.rings = 1
		st.set_color(Color(0.35, 0.26, 0.18) if kind != "birch" else Color(0.85, 0.83, 0.78))
		_add_prim(st, trunk, Vector3(0, 2, 0))
		var leaf := Color(1, 1, 1)
		if kind == "pine":
			for k in 3:
				var cone := CylinderMesh.new()
				cone.top_radius = 0.0
				cone.bottom_radius = 3.6 - k * 0.9
				cone.height = 5.0
				cone.radial_segments = 7
				cone.rings = 1
				st.set_color(leaf.darkened(0.15 * k))
				_add_prim(st, cone, Vector3(0, 5.0 + k * 3.0, 0))
		else:
			var blobs := [[Vector3(0, 8.5, 0), 4.2], [Vector3(1.8, 7.0, 0.8), 3.0], [Vector3(-1.5, 7.3, -1.2), 3.1]]
			if kind == "birch":
				blobs = [[Vector3(0, 9.5, 0), 2.6], [Vector3(0.6, 7.6, 0.5), 2.2]]
			for bl in blobs:
				var sp := SphereMesh.new()
				sp.radius = bl[1]
				sp.height = bl[1] * 1.8
				sp.radial_segments = 7
				sp.rings = 3
				st.set_color(leaf)
				_add_prim(st, sp, bl[0])
		var m := st.commit()
		var mat := StandardMaterial3D.new()
		mat.vertex_color_use_as_albedo = true
		mat.vertex_color_is_srgb = true
		mat.disable_receive_shadows = true   # crowns shadowing each other read as black blots from above
		mat.roughness = 1.0
		m.surface_set_material(0, mat)
		out.append(m)
	return out


func _trees() -> void:
	## Renderer-only: woodland cells are world data; which tree stands where is decided here, by hash.
	var t: Dictionary = world["terrain"]
	var cell := float(t["cell"])
	var per := int(args.get("trees", "3"))
	var meshes := _tree_meshes()
	var spots := [[], [], []]
	var rx := RegEx.new()
	rx.compile("([a-z])(\\d+)")
	for j in int(t["ny"]):
		var i := 0
		for m in rx.search_all(t["ground"][j]):
			var n := int(m.get_string(2))
			if m.get_string(1) == "f":
				for k in n:
					for q in per:
						var h := hash(Vector3i(i + k, j, q))
						var kind := 0 if h % 10 < 6 else (1 if h % 10 < 8 else 2)
						var x := (i + k + float(h % 97) / 97.0) * cell
						var y := (j + float((h / 97) % 89) / 89.0) * cell
						spots[kind].append([P(x, y), 1.15 + float((h / 9000) % 70) / 100.0, h])
			i += n
	var greens := [Color(0.24, 0.34, 0.13), Color(0.30, 0.38, 0.15), Color(0.21, 0.31, 0.14), Color(0.36, 0.40, 0.17)]
	# one MultiMesh per kind per 600 m tile, so the camera skips tiles it cannot see (a phone cannot draw them all)
	var tiles := {}
	for kind in 3:
		for sp in spots[kind]:
			var key := Vector3i(int(floor((sp[0] as Vector3).x / 600.0)), int(floor((sp[0] as Vector3).z / 600.0)), kind)
			if not tiles.has(key):
				tiles[key] = []
			tiles[key].append(sp)
	for key in tiles:
		var kind: int = key.z
		var list: Array = tiles[key]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.mesh = meshes[kind]
		mm.instance_count = list.size()
		for idx in list.size():
			var sp: Array = list[idx]
			var s: float = sp[1]
			mm.set_instance_transform(idx, Transform3D(Basis(Vector3.UP, float(sp[2] % 628) / 100.0) * Basis.from_scale(Vector3(s, s * (0.9 + float(sp[2] % 30) / 100.0), s)), sp[0]))
			var g: Color = greens[int(sp[2]) % greens.size()]
			if kind == 2:
				g = Color(0.15, 0.26, 0.17)
			mm.set_instance_color(idx, g)
		var mmi := MultiMeshInstance3D.new()
		mmi.multimesh = mm
		_tag(mmi, "", "renderer-only: individual trees inside world-generated woodland cells")
		add_child(mmi)
		tree_mms.append(mmi)


func _finish_hedges() -> void:
	if hedge_root == null:
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = hedge_mesh
	mm.instance_count = hedges.size()
	for i in hedges.size():
		mm.set_instance_transform(i, hedges[i])
	hedge_root.multimesh = mm


const SEASON := {
	# month: [grass tint, crop colour, crop growth]; a look that follows the simulated month, not a simulated crop
	1: [Color(0.86, 0.84, 0.74), Color(0.42, 0.40, 0.28), 0.05], 2: [Color(0.88, 0.88, 0.76), Color(0.42, 0.42, 0.28), 0.08],
	3: [Color(0.95, 1.0, 0.82), Color(0.40, 0.52, 0.24), 0.18], 4: [Color(0.97, 1.0, 0.86), Color(0.38, 0.50, 0.22), 0.4],
	5: [Color(0.98, 1.0, 0.86), Color(0.38, 0.50, 0.20), 0.65], 6: [Color(1.0, 1.0, 0.84), Color(0.46, 0.52, 0.20), 0.85],
	7: [Color(1.02, 1.02, 0.80), Color(0.66, 0.62, 0.26), 0.95], 8: [Color(1.05, 0.98, 0.76), Color(0.80, 0.66, 0.30), 1.0],
	9: [Color(1.02, 0.96, 0.76), Color(0.74, 0.66, 0.42), 0.3], 10: [Color(0.98, 0.92, 0.74), Color(0.45, 0.40, 0.26), 0.06],
	11: [Color(0.92, 0.88, 0.74), Color(0.40, 0.48, 0.26), 0.12], 12: [Color(0.86, 0.84, 0.74), Color(0.40, 0.44, 0.27), 0.12]}


func _season() -> void:
	var mo := unit % 12 + 1
	if mo == season_month:
		return
	season_month = mo
	var s: Array = SEASON[mo]
	if terrain_mat:
		terrain_mat.set_shader_parameter("season_tint", Vector3(s[0].r, s[0].g, s[0].b))
	for fm in field_mats:
		fm.set_shader_parameter("crop", s[1])
		fm.set_shader_parameter("growth", s[2])
	var leaf: Color = Color(1, 1, 1) if mo in [4, 5, 6, 7, 8, 9] else (Color(1.15, 0.92, 0.6) if mo in [10, 11] else Color(0.85, 0.8, 0.65))
	for mmi in tree_mms:
		mmi.material_overlay = null
		(mmi.multimesh.mesh.surface_get_material(0) as StandardMaterial3D).albedo_color = leaf


func _puff_tex() -> Texture2D:
	## A soft round puff for smoke (renderer-only).
	if puff_tex == null:
		var g := Gradient.new()
		g.set_color(0, Color(1, 1, 1, 0.9))
		g.set_color(1, Color(1, 1, 1, 0.0))
		var t := GradientTexture2D.new()
		t.gradient = g
		t.fill = GradientTexture2D.FILL_RADIAL
		t.fill_from = Vector2(0.5, 0.5)
		t.fill_to = Vector2(1.0, 0.5)
		t.width = 64
		t.height = 64
		puff_tex = t
	return puff_tex


func _smoke(bid: String, on: bool) -> void:
	## Chimney smoke only from a house the simulation says is lived in (occupancy derived from its household).
	## The smoke itself is renderer-only.
	if not on:
		if smokes.has(bid):
			smokes[bid].emitting = false
		return
	if smokes.has(bid):
		smokes[bid].emitting = true
		return
	var o: Dictionary = objs[bid]
	var p := CPUParticles3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(1.6, 1.6)
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	m.vertex_color_use_as_albedo = true
	m.albedo_texture = _puff_tex()
	q.material = m
	p.mesh = q
	p.amount = 10
	p.lifetime = 5.0
	p.preprocess = 5.0
	p.use_fixed_seed = true          # same smoke for the same house, so a screenshot repeats exactly
	p.seed = hash(bid) & 0x7fffffff
	if args.has("shot"):
		p.speed_scale = 0.0          # still frame: smoke held at its preprocessed state
	p.direction = Vector3(0.25, 1, 0.1)
	p.spread = 8.0
	p.gravity = Vector3(0.35, 0.25, 0.1)
	p.initial_velocity_min = 0.8
	p.initial_velocity_max = 1.3
	p.scale_amount_min = 0.8
	p.scale_amount_max = 1.6
	var sc := Curve.new()
	sc.add_point(Vector2(0, 0.5))
	sc.add_point(Vector2(1, 2.6))
	p.scale_amount_curve = sc
	var g := Gradient.new()
	g.set_color(0, Color(0.85, 0.84, 0.82, 0.55))
	g.set_color(1, Color(0.9, 0.9, 0.9, 0.0))
	p.color_ramp = g
	var h := 10.0 if o["kind"] == "hall" else 7.0
	p.position = P(o["pos"][0], o["pos"][1], h)
	_tag(p, bid, "renderer-only smoke, shown only while the house is lived in")
	add_child(p)
	smokes[bid] = p


func _camera() -> void:
	cam = Camera3D.new()
	cam.projection = Camera3D.PROJECTION_PERSPECTIVE
	cam.fov = CAM_FOV
	cam.near = 1.0
	cam.far = 60000.0
	add_child(cam)
	_place_camera()


func _place_camera() -> void:
	## A perspective camera that looks down steeply over the region and tilts toward the horizon as it closes in.
	## cam_size = how many metres of ground fill the screen's height at the target.
	var vp := get_viewport().get_visible_rect().size
	var t := clampf(log(cam_size / 60.0) / log(5200.0 / 60.0), 0.0, 1.0)
	var pitch := deg_to_rad(lerpf(26.0, 58.0, t))
	var span := cam_size * (vp.y / vp.x if cam.keep_aspect == Camera3D.KEEP_WIDTH else 1.0)
	var dist := cam_size * 0.5 / tan(deg_to_rad(CAM_FOV) * 0.5)   # fov spans the kept axis, which cam_size measures
	var ground := cam_target
	ground.y = ground_at(cam_target)
	var dir := Vector3(sin(cam_yaw) * cos(pitch), sin(pitch), cos(cam_yaw) * cos(pitch))
	cam.position = ground + dir * dist
	cam.look_at(ground, Vector3.UP)
	cam.v_offset = -(covered_px / 2.0) / vp.y * span
	if env_res:
		env_res.fog_density = 0.022 / dist
	# far out, woods are drawn as canopy in the ground shader instead of single trees
	var far := cam_size > TREE_FAR
	for mmi in tree_mms:
		mmi.visible = not far
	if terrain_mat:
		terrain_mat.set_shader_parameter("canopy", 1.0 if far else 0.0)
	_tiers()


func focus(id: String) -> void:
	if id == "region":
		cam_target = Vector3.ZERO
		cam_size = maxf(W, H) * 0.87
	elif objs.has(id) and objs[id].has("pos"):
		cam_target = P(objs[id]["pos"][0], objs[id]["pos"][1])
		cam_size = (520.0 if objs[id].get("place_kind", "") == "village" and places.size() == 1 else 170.0) if objs[id]["kind"] == "place" else 70.0
	_place_camera()


# ------------------------------------------------------------------ state at a month

func set_unit(u: int) -> void:
	unit = clampi(u, u0, u1)
	st_people = {}
	st_build = {}
	st_parcels = {}
	st_beliefs = {}
	st_watches = []
	for k in range(u0, unit + 1):
		var m: Dictionary = months.get(str(k), {})
		if not m.has("state"):
			continue
		var s: Dictionary = m["state"]
		st_people.merge(s["people"], true)
		st_build.merge(s["buildings"], true)
		st_parcels.merge(s["parcels"], true)
		for pid in s["beliefs"]:
			if not st_beliefs.has(pid):
				st_beliefs[pid] = {}
			for tag in s["beliefs"][pid]:
				var b = s["beliefs"][pid][tag]
				if b == null:
					st_beliefs[pid].erase(tag)
				else:
					st_beliefs[pid][tag] = b
		st_watches = s["watches"]
	located = {}
	if week_count == 0:
		for l in months.get(str(unit), {}).get("located", []):
			located[l[0]] = [l[1], l[2], l[3]]
		_apply()


func set_week(k: int) -> void:
	## The living region: one week of the regional clock. Month state as at the start of its month; where people are
	## comes from this week's records (market, road, court, the hall), or their recorded settlement.
	week = clampi(k, 0, week_count - 1)
	var wk: Dictionary = weeks["weeks"][week]
	if int(wk["unit"]) != unit or st_people.is_empty():
		set_unit(int(wk["unit"]))
	located = {}
	for a in weeks["activity"].get(str(week), []):
		var prev: Array = located.get(a[0], [])
		if prev.is_empty() or String(prev[2]).begins_with("in their own"):
			located[a[0]] = [a[3], a[1], a[4], a[2]]
	_apply()


func _resident(pid: String) -> String:
	## The settlement the simulation records this person in this week ("" if not represented).
	if week_count == 0:
		return ""
	var g = weeks["gone"].get(pid)
	if g != null and week >= int(g[0]):
		return ""
	var place := ""
	for r in weeks["residence"].get(pid, []):
		if int(r[0]) <= week:
			place = r[1]
	return place


func _current_records() -> Array:
	var recs: Array = months.get(str(unit), {}).get("records", [])
	if week_count == 0:
		return recs
	var wn := int(weeks["weeks"][week]["week"])
	return recs.filter(func(r): return r.get("week") != null and int(r["week"]) == wn)


func _step(d: int) -> void:
	if week_count > 0:
		set_week((week + d + week_count) % week_count)
	else:
		set_unit(unit + d if unit + d <= u1 else u0)


func _step_month(d: int) -> void:
	if week_count > 0:
		set_week(week_first.get(clampi(unit + d, u0, u1), week))
	else:
		set_unit(unit + d)


func _apply() -> void:
	for bid in nodes:
		var occ: String = st_build.get(bid, {}).get("occupancy", "lived in")
		var tr := 0.0 if occ == "lived in" else (0.55 if occ == "empty" else 0.8)
		_set_transparency(nodes[bid], tr)
		var bs: Dictionary = st_build.get(bid, {})
		var frac := 1.0 if bs.get("fortified", false) else (float(bs["work"][0]) / float(bs["work"][1]) if bs.get("work") != null else 0.0)
		_fort(bid, frac, bs.get("fortified", false))
		if objs[bid]["kind"] in ["house", "hall"]:
			_smoke(bid, occ == "lived in" and int(bs.get("at_home", 1)) > 0)
	_season()
	_people()
	_events()
	_watches()
	var y := unit / 12
	var mo := unit % 12 + 1
	if ui_layer != null:
		ui_month.text = _date_text()
	if selected != "":
		select(selected)
	elif menu != "" and ui_right != null and ui_right.visible:
		_menu(menu)


func _fort(bid: String, frac: float, done: bool) -> void:
	## Ditch, bank and palisade, drawn only when the simulation records the work (posts in proportion to the
	## labour recorded so far; the ditch once the record says the hall is fortified). Which posts: the renderer's.
	var key := "%s|%d|%s" % [bid, int(frac * 36.0), done]
	if forts.has(bid) and forts[bid].get_meta("key") == key:
		return
	if forts.has(bid):
		forts[bid].queue_free()
		forts.erase(bid)
	if frac <= 0.0:
		return
	var o: Dictionary = objs[bid]
	var root := Node3D.new()
	root.set_meta("key", key)
	_tag(root, bid, "palisade drawn from the simulation's fortification records; post placement renderer-only")
	var c := P(o["pos"][0], o["pos"][1])
	var r := maxf(float(o["size"][0]), float(o["size"][1])) * 0.9 + 9.0
	var post := CylinderMesh.new()
	post.top_radius = 0.22
	post.bottom_radius = 0.28
	post.height = 3.2
	post.radial_segments = 6
	var wood := StandardMaterial3D.new()
	wood.albedo_color = Color(0.42, 0.32, 0.22)
	var n := int(frac * 72.0)
	for i in n:
		var a := TAU * float(i) / 72.0
		var mi := MeshInstance3D.new()
		mi.mesh = post
		mi.material_override = wood
		mi.position = c + Vector3(cos(a) * r, 1.6 + 0.15 * sin(i * 7.0), sin(a) * r)
		root.add_child(mi)
	if done:
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		st.set_normal(Vector3.UP)
		for i in 48:
			var a0 := TAU * i / 48.0
			var a1 := TAU * (i + 1) / 48.0
			var p0 := Vector3(cos(a0), 0, sin(a0))
			var p1 := Vector3(cos(a1), 0, sin(a1))
			var y := Vector3(0, 0.3, 0)
			st.add_vertex(c + p0 * (r + 2.5) + y); st.add_vertex(c + p1 * (r + 5.5) + y); st.add_vertex(c + p1 * (r + 2.5) + y)
			st.add_vertex(c + p0 * (r + 2.5) + y); st.add_vertex(c + p0 * (r + 5.5) + y); st.add_vertex(c + p1 * (r + 5.5) + y)
		var ditch := MeshInstance3D.new()
		ditch.mesh = st.commit()
		var dm := StandardMaterial3D.new()
		dm.albedo_color = Color(0.25, 0.22, 0.17)
		dm.cull_mode = BaseMaterial3D.CULL_DISABLED
		ditch.material_override = dm
		root.add_child(ditch)
	add_child(root)
	forts[bid] = root


func _set_transparency(n: Node, t: float) -> void:
	if n is GeometryInstance3D:
		n.transparency = t
	for c in n.get_children():
		_set_transparency(c, t)


func _home_pos(pid: String) -> Vector3:
	var hid: String = st_people.get(pid, {}).get("household", people[pid]["household"])
	var bid: String = house_of.get(hid, "bld:" + hid)   # living region: sim building ids; older packs: bld:<hid>
	if objs.has(bid):
		var o: Dictionary = objs[bid]
		var a := float(hash(pid) % 628) / 100.0
		return P(o["pos"][0] + cos(a) * 10.0, o["pos"][1] + sin(a) * 10.0)
	return Vector3(INF, 0, 0)


func _obj_pos(id: String, pid: String) -> Vector3:
	var o: Dictionary = objs.get(id, {})
	var a := float(hash(pid) % 628) / 100.0
	if o.get("kind", "") == "market_place" and o.has("polygon"):
		var mc: Array = o["polygon"]
		var rr := 7.0 + float((hash(pid) / 628) % 90) / 10.0     # spread over the open ground, clear of the cross
		return P((mc[0][0] + mc[2][0]) / 2.0 + cos(a) * rr, (mc[0][1] + mc[2][1]) / 2.0 + sin(a) * rr)
	if o.has("pos"):
		return P(o["pos"][0] + cos(a) * 6.0, o["pos"][1] + sin(a) * 6.0)
	if o.get("kind", "") == "parcel" and o.has("polygon") and o["polygon"].size() >= 4:
		var q := _in_strip(o["polygon"], pid)          # somewhere along the strip they work (where on it is the renderer's)
		return P(q.x, q.y)
	if o.has("polygon"):
		var c: Array = o["polygon"]
		return P((c[0][0] + c[2][0]) / 2.0 + cos(a) * 5.0, (c[0][1] + c[2][1]) / 2.0 + sin(a) * 5.0)
	if o.has("points"):
		var pts: Array = o["points"]
		var p: Array = pts[pts.size() / 2]
		return P(p[0] + cos(a) * 4.0, p[1] + sin(a) * 4.0)
	return Vector3(INF, 0, 0)


func _in_strip(c: Array, pid: String) -> Vector2:
	var u := 0.2 + float(hash(pid + "u") % 600) / 1000.0
	var v := 0.15 + float(hash(pid + "v") % 700) / 1000.0
	var c0 := Vector2(c[0][0], c[0][1])
	var c1 := Vector2(c[1][0], c[1][1])
	var c2 := Vector2(c[2][0], c[2][1])
	var c3 := Vector2(c[3][0], c[3][1])
	return c0.lerp(c1, u).lerp(c3.lerp(c2, u), v)


func _pose(n: Node3D, pid: String, verb: String, face: float) -> void:
	## The simulated verb shown as a posture: bent to the work, sitting at rest, standing to attend or visit,
	## upright and facing the way when walking. Only the posture is the renderer's.
	if n.get_child_count() == 0:
		return                                           # sprite mode: the body sheets keep their own idle frames
	var body: Node3D = n.get_child(0)
	if not n.has_meta("stoop"):
		n.set_meta("stoop", -body.rotation.x)
	var stoop: float = n.get_meta("stoop")
	body.rotation.x = -(stoop + (0.55 if verb == "working" else 0.0))
	body.position.y = -0.38 if verb == "resting" else 0.0
	body.position.z = 0.12 if verb == "working" else 0.0
	n.rotation.y = face if face != INF else float(hash(pid) % 628) / 100.0


func _facing(pid: String, plan: Dictionary, at: String) -> float:
	## Which way a person faces: along the road when walking, down the strip when working it, toward the building
	## they are at otherwise. INF = no reason to face anywhere in particular.
	if plan.get("verb", "") == "travelling":
		var path := _walk_path(pid, plan)
		if path.size() >= 2:
			var t := clampf((hour - float(plan["start"])) / maxf(0.001, float(plan["end"]) - float(plan["start"])), 0.0, 0.99)
			var d := _along_path(path, minf(t + 0.01, 1.0)) - _along_path(path, t)
			if d.length() > 0.001:
				return atan2(d.x, d.y) + PI            # layout y is north (-z), Godot faces -z
	var o: Dictionary = objs.get(at, {})
	if o.get("kind", "") == "parcel" and o.has("polygon") and o["polygon"].size() >= 4:
		var c: Array = o["polygon"]
		var d2 := Vector2(c[3][0] - c[0][0], c[3][1] - c[0][1])
		return atan2(d2.x, d2.y) + (PI if hash(pid) % 2 == 0 else 0.0) + PI
	return INF


func _look(pid: String) -> Dictionary:
	## The person's current appearance recipe from the feed (identity seed = person id; wealth, age band and
	## occupation as the simulation last set them), or {} for feeds without one.
	return st_people.get(pid, {}).get("appearance", people.get(pid, {}).get("appearance", {}))


func _look_kind(pid: String, hid: String) -> String:
	## What the figure builders take as "household kind": dyed cloth comes from the simulated wealth band when the
	## feed has one (a lord's servants are not dressed as the lord), else from the household, as before.
	var a := _look(pid)
	if a.is_empty():
		return hh_kind.get(hid, "")
	return "lordship" if a.get("wealth_band", "") == "lordly" else ("cottage" if hh_kind.get(hid, "") == "lordship" else hh_kind.get(hid, ""))


func _today() -> Dictionary:
	return day_plans.get("%d:%d" % [week, day], {})


func _plan_entry(pid: String) -> Dictionary:
	## What the simulation has this person doing at this hour, or {} when no day plan covers this week.
	var es: Array = _today().get(pid, [])
	for e in es:
		if hour >= float(e["start"]) and hour < float(e["end"]):
			return e
	return {}


func _place_xy(id: String, pid: String) -> Vector2:
	var v := _home_pos(pid) if objs.get(id, {}).get("kind", "") in ["house", "hall", "toft"] and \
		objs.get(id, {}).get("household", "") == st_people.get(pid, {}).get("household", people[pid]["household"]) else _obj_pos(id, pid)
	return Vector2(v.x + W / 2.0, -v.z + H / 2.0) if v.x != INF else Vector2(INF, 0)


func _plan_pos(pid: String, e: Dictionary) -> Vector3:
	var verb: String = e["verb"]
	if verb == "sleeping" or verb == "away":
		return Vector3(INF, 0, 0)          # indoors asleep, or away from the village: not drawn
	if verb == "travelling":
		var path := _walk_path(pid, e)
		if path.size() >= 2:
			var t := clampf((hour - float(e["start"])) / maxf(0.001, float(e["end"]) - float(e["start"])), 0.0, 1.0)
			var q := _along_path(path, t)
			return P(q.x, q.y)
	var xy := _place_xy(e["place"], pid)
	return P(xy.x, xy.y) if xy.x != INF else Vector3(INF, 0, 0)


func _walk_path(pid: String, e: Dictionary) -> PackedVector2Array:
	## A walk the simulation planned, from, along its roads, to: drawn along each road's line between the points
	## nearest where the walker joins and leaves it (the line is the renderer's; the route and timing are simulated).
	var route: Array = e.get("route", [e.get("from", e["place"]), e["place"]])
	var out := PackedVector2Array()
	var a := _place_xy(String(route[0]), pid)
	var b := _place_xy(String(route[-1]), pid)
	if a.x == INF or b.x == INF:
		return out
	out.append(a)
	for i in range(1, route.size() - 1):
		var o: Dictionary = objs.get(String(route[i]), {})
		if not o.has("points"):
			continue
		var pts := PackedVector2Array()
		for q in o["points"]:
			pts.append(Vector2(float(q[0]), float(q[1])))
		var nxt := b
		for j in range(i + 1, route.size()):
			var on: Dictionary = objs.get(String(route[j]), {})
			if on.has("points"):
				nxt = _nearest_on(on["points"], out[-1])[1]
				break
		var enter := _nearest_on_pts(pts, out[-1])
		var leave := _nearest_on_pts(pts, nxt)
		out.append(enter[1])
		var lo := int(enter[0])
		var hi := int(leave[0])
		if lo < hi:
			for k in range(lo + 1, hi + 1):
				out.append(pts[k])
		elif lo > hi:
			for k in range(lo, hi, -1):
				out.append(pts[k])
		out.append(leave[1])
	out.append(b)
	return out


func _nearest_on(points: Array, p: Vector2) -> Array:
	var pts := PackedVector2Array()
	for q in points:
		pts.append(Vector2(float(q[0]), float(q[1])))
	return _nearest_on_pts(pts, p)


func _nearest_on_pts(pts: PackedVector2Array, p: Vector2) -> Array:
	## [segment index, nearest point] of a polyline to p.
	var best := [0, pts[0]]
	var bd := INF
	for k in range(pts.size() - 1):
		var q := Geometry2D.get_closest_point_to_segment(p, pts[k], pts[k + 1])
		var d := q.distance_squared_to(p)
		if d < bd:
			bd = d
			best = [k, q]
	return best


func _along_path(path: PackedVector2Array, t: float) -> Vector2:
	var total := 0.0
	for k in range(path.size() - 1):
		total += path[k].distance_to(path[k + 1])
	var want := total * t
	for k in range(path.size() - 1):
		var seg := path[k].distance_to(path[k + 1])
		if want <= seg or k == path.size() - 2:
			return path[k].lerp(path[k + 1], clampf(want / maxf(seg, 0.001), 0.0, 1.0))
		want -= seg
	return path[-1]


func _age(pid: String) -> float:
	return float(unit - int(people[pid]["born"])) / 12.0


func _people() -> void:
	lit_houses = {}
	for pid in people:
		var s: Dictionary = st_people.get(pid, {})
		var dead: bool = s.get("dead", false)
		var away: bool = s.get("away", false)
		var hid: String = s.get("household", people[pid]["household"])
		var n: Node3D = pnodes.get(pid)
		if _age(pid) < 0.0:
			if n != null:
				n.visible = false
				if sprites:
					sprites.place(pid, n.position, false, 1.0, 1.0)
			continue
		var look := _look_kind(pid, hid)
		var gear := Figures.gear_of(_look(pid))
		var stage := "%s|%d|%s" % [look, int(_age(pid) / 6.0), gear]
		if n != null and n.get_meta("stage", "") != stage:
			n.queue_free()        # grew up or moved household: rebuild from the same seed
			n = null
		if n == null:
			if sprites:
				n = Node3D.new()     # the sprite layer draws the person; this marker keeps id, position and picking
				sprites.set_person(pid, people[pid]["sex"], _age(pid), look)
			else:
				n = Figures.build(pid, people[pid]["sex"], _age(pid), look)
				Figures.add_gear(n, gear)
			n.set_meta("stage", stage)
			n.rotation.y = float(hash(pid) % 628) / 100.0
			_tag(n, pid, "clothes renderer-only; position simulated when located, else drawn at home (renderer-derived)")
			add_child(n)
			pnodes[pid] = n
		var pos := Vector3(INF, 0, 0)
		var tr := 0.0
		var at := house_of.get(hid, "bld:" + hid) as String
		var doing := "at home"
		var plan := _plan_entry(pid)
		if not plan.is_empty() and plan["verb"] in ["sleeping", "resting"] and objs.get(plan["place"], {}).get("kind", "") in ["house", "hall"]:
			lit_houses[plan["place"]] = true
		if not plan.is_empty():
			pos = _plan_pos(pid, plan)      # the simulation's hour-by-hour day; INF = indoors asleep, or away
			at = plan["place"]
			doing = plan.get("activity", plan["verb"])
		elif located.has(pid) and located[pid][0] != "away":
			pos = _obj_pos(located[pid][0], pid)
			at = located[pid][0]
			doing = located[pid][3] if located[pid].size() > 3 else ""
		elif week_count > 0 and _resident(pid) != "":
			pos = _home_pos(pid)
			tr = 0.0          # in their settlement this week (recorded); where in it is the renderer's
		elif week_count == 0 and not dead and not away:
			pos = _home_pos(pid)
			tr = 0.55         # not simulated where: drawn at home, faded
		n.visible = pos.x != INF
		if n.visible:
			n.position = pos
			var verb: String = plan.get("verb", "working" if located.has(pid) else "resting")
			_pose(n, pid, verb, _facing(pid, plan, at))
			_set_transparency(n, tr)
		n.scale = Vector3.ONE * FIG_SCALE * (1.0 if pid != selected else 1.25)   # drawn larger than life so people can be seen
		n.set_meta("fade", tr)
		if not n.has_meta("cloth"):
			n.set_meta("cloth", Figures.recipe(pid, people[pid]["sex"], _age(pid), look)["cloth"])
		drawn[pid] = {"pos": pos if n.visible else Vector3(INF, 0, 0), "cloth": n.get_meta("cloth"),
			"at": at if objs.has(at) else "", "group": _tier_group(at), "doing": doing}
	_tiers()
	_daylight()
	_caption()


func _tiers() -> void:
	## Choose each person's representation for this camera, and draw the distant ones and the place markers.
	## Positions and colours come from `drawn`, so changing tier never moves or recolours anyone.
	if tiers == null or cam == null:
		return
	var important := {}
	for pid in [selected, you]:
		if people.has(pid):
			important[pid] = true
	if people.has(you):
		for m in _members(st_people.get(you, {}).get("household", people[you]["household"])):
			important[m] = true
	var px := get_viewport().get_visible_rect().size.y / maxf(cam_size, 1.0)
	tiers.update(cam_size, px, drawn, important, objs)
	for pid in pnodes:
		var n: Node3D = pnodes[pid]
		var shown: bool = tiers.tier_of.get(pid, "hidden") == "detailed"
		n.visible = shown
		if shown and not sprites:                       # past NEAR a detailed figure fades as its distant one fades in
			var f := 0.0 if important.has(pid) else PopulationTiers.fade_in(cam_size, PopulationTiers.NEAR)
			_set_transparency(n, maxf(float(n.get_meta("fade", 0.0)), f))
		if sprites:
			sprites.place(pid, n.position, shown, n.get_meta("fade", 0.0), FIG_SCALE * (1.0 if pid != selected else 1.25))
	if sprites:
		sprites.commit()


func _tier_group(at: String) -> String:
	## Where a person is summarised in the marker tier: strips by their field, houses, tofts and streets as the
	## village, anything else (mill, wood, meadow, church...) as itself.
	var o: Dictionary = objs.get(at, {})
	var k: String = o.get("kind", "")
	if k == "parcel" or k == "furlong":
		return String(o.get("field", "the fields"))
	if k in ["house", "hall", "toft", "road", "green", "place", "smithy", "church", "churchyard", ""]:
		return "village"
	return at


func _marker(at: Vector3, text: String, col: Color, parent: Node3D, id := "") -> void:
	var l := Label3D.new()
	_tag(l, id, "marker for a record or watch")
	l.text = text
	l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	l.fixed_size = true
	l.pixel_size = 0.00035   # fixed on screen under the perspective camera
	l.font_size = 26
	l.outline_size = 8
	l.modulate = col
	l.no_depth_test = true
	l.position = at + Vector3(0, 12, 0)
	parent.add_child(l)


func _events() -> void:
	for c in event_root.get_children():
		c.queue_free()
	var lines := []
	for r in _current_records():
		if r["kind"] == "decision":
			continue
		lines.append("· [url=rec:%s]%s[/url]" % [r["id"], r["text"]])
		if not r["kind"] in NOTABLE:
			continue
		var objs_r: Array = r.get("objects", [])
		if objs_r.size() > 0:
			var p := _obj_pos(objs_r[0], r["id"])
			if p.x != INF:
				_marker(p, r["kind"].replace("_", " "), EVENT_COL.get(r["kind"], Color(1, 0.85, 0.3)), event_root, r["id"])
	ui_events.text = ("[b]This week[/b]\n" if week_count > 0 else "[b]This month[/b]\n") + ("\n".join(lines) if lines else "[i]a quiet week: nothing recorded[/i]")


func _watches() -> void:
	for c in watch_root.get_children():
		c.queue_free()
	for wv in st_watches:
		var p := _home_pos(wv["protector"])
		if p.x != INF:
			_marker(p + Vector3(0, 6, 0), "watch (%d guards, covers %d)" % [wv["guards"].size(), wv["covers"].size()], Color(0.5, 0.8, 1.0), watch_root, str(wv["id"]))


# ------------------------------------------------------------------ audit (Gate A)

func _tag(n: Node, id: String, note := "") -> void:
	## Every drawn thing carries the id of the world object it shows, or says it is renderer-only.
	n.set_meta("atlas_id", id)
	n.set_meta("atlas_note", note)


func _owner_tag(n: Node) -> Node:
	while n != null and n != self:
		if n.has_meta("atlas_id"):
			return n
		n = n.get_parent()
	return null


func audit() -> Dictionary:
	var tagged := 0
	var renderer_only := 0
	var unknown_ids := []
	var untagged := []
	var stack: Array[Node] = [self]
	while stack:
		var n: Node = stack.pop_back()
		for c in n.get_children():
			stack.append(c)
		if not (n is GeometryInstance3D) or not (n as Node3D).is_visible_in_tree():
			continue
		var o := _owner_tag(n)
		if o == null:
			untagged.append(str(get_path_to(n)))
			continue
		var id: String = o.get_meta("atlas_id")
		if id == "":
			renderer_only += 1
		elif objs.has(id) or people.has(id) or rec_index.has(id) or id == "atlas:terrain" or id.begins_with("watch") or id.begins_with("prot") or id.begins_with("reg:"):
			tagged += 1
		elif not unknown_ids.has(id):
			unknown_ids.append(id)
	var st := {}
	for pid in pnodes:
		var f: Node3D = pnodes[pid]
		if drawn.get(pid, {}).get("pos", Vector3(INF, 0, 0)).x != INF:     # drawn in some tier: same place in every tier
			var gi := _first_mesh(f)
			var fade: float = f.get_meta("fade", 0.0)   # the feed's fade (unknown whereabouts), not a tier's cross-fade
			st[pid] = [snappedf(f.position.x, 0.01), snappedf(f.position.z, 0.01), snappedf(fade, 0.01)]
	for bid in nodes:
		var gi := _first_mesh(nodes[bid])
		st[bid] = snappedf(gi.transparency if gi else 0.0, 0.01)
	var markers := []
	for c in event_root.get_children():
		markers.append(c.get_meta("atlas_id", ""))
	if sprites:     # one MultiMesh draws everyone: count its instances by the person each one shows
		renderer_only -= 1
		for pid in sprites.rows:
			if people.has(pid):
				tagged += 1
			elif not unknown_ids.has(pid):
				unknown_ids.append(pid)
	return {"unit": unit, "tagged": tagged, "renderer_only": renderer_only, "untagged": untagged.slice(0, 20),
		"untagged_count": untagged.size(), "unknown_ids": unknown_ids, "state": st, "markers": markers,
		"tiers": tiers.tier_of.duplicate() if tiers else {}, "cloth": _cloths()}


func _cloths() -> Dictionary:
	var out := {}
	for pid in drawn:
		out[pid] = drawn[pid]["cloth"].to_html(false)
	return out


# ------------------------------------------------------------------ story cards

func _index() -> void:
	var seen := {}
	for r in world.get("start_records", []):
		rec_index[r["id"]] = [u0, r]
	for k in range(u0, u1 + 1):
		var m: Dictionary = months.get(str(k), {})
		for r in m.get("records", []):
			rec_index[r["id"]] = [k, r]
			for c in r.get("causes", []):
				if not followed_by.has(c):
					followed_by[c] = []
				followed_by[c].append(r["id"])
		var bl = m.get("state", {}).get("beliefs")
		if bl == null:
			continue
		for pid in bl:
			for tag in bl[pid]:
				var b = bl[pid][tag]
				if b == null or b.get("record") == null:
					continue
				var key := "%s|%s|%s" % [pid, tag, b["record"]]
				if seen.has(key):
					continue
				seen[key] = true
				if not heard_of.has(b["record"]):
					heard_of[b["record"]] = []
				heard_of[b["record"]].append([k, pid, tag, b])


func _cause_line(c: String) -> String:
	if rec_index.has(c):
		var r: Dictionary = rec_index[c][1]
		return "[url=rec:%s]%s[/url] %s: %s" % [c, c, r["kind"], r["text"]]
	if c.begins_with("config:"):
		return "%s [color=#888](a model setting or rule, not an event)[/color]" % c
	return "%s [color=#888](not in this export)[/color]" % c


func story(rid: String) -> void:
	## One record as a story card. Reality (the record), observation (who saw it), belief (who heard and what they
	## now hold) and consequence (records that cite it) are kept in separate sections and counted separately.
	if not rec_index.has(rid):
		_set_info("record %s is not in this export" % rid)
		return
	var ku: int = rec_index[rid][0]
	var r: Dictionary = rec_index[rid][1]
	var t := "[b]Story card[/b] %s\n[b]What happened[/b] [color=#888](simulation record: the world's truth)[/color]\n%s\n" % [rid, r["text"]]
	t += "[color=#888]kind %s, year %d month %d, week %s[/color]\n" % [r["kind"], ku / 12, ku % 12 + 1, str(int(r["week"])) if r.has("week") else "?"]
	for k in ["actor", "target"]:
		if r.get(k):
			t += "%s: [url=%s]%s[/url]\n" % [k, r[k], _pname(r[k])]
	for o in r.get("objects", []):
		t += "where: [url=%s]%s[/url]\n" % [o, objs[o].get("name", o) if objs.has(o) else o]
	t += "\n[b]Why[/b] [color=#888](only the causes the simulation recorded; nothing else is claimed)[/color]\n"
	var cs: Array = r.get("causes", [])
	if cs.is_empty():
		t += "[i]no cause recorded: uncertain[/i]\n"
	for c in cs:
		t += "- " + _cause_line(c) + "\n"
	var saw := []
	var heard := []
	var other := []
	var held := 0
	var wrong := 0
	for e in heard_of.get(rid, []):
		var b: Dictionary = e[3]
		var line := "[url=%s]%s[/url]: \"%s\" (%.2f, %s%s)" % [e[1], _pname(e[1]), b["text"], b["confidence"], "held" if b["accepted"] else "doubted", ", from " + _pname(b["from"]) if b.get("from") else ""]
		if show_truth:
			line += " [color=#e55]false[/color]" if b.get("true") == false else " [color=#6c6]true[/color]"
		if b["accepted"]:
			held += 1
		if b.get("true") == false:
			wrong += 1
		var src := str(b["source"])
		if src in OBSERVED_SOURCES:
			saw.append(line)
		elif src in REPORTED_SOURCES:
			heard.append(line)
		else:
			other.append(line + " [color=#888](%s)[/color]" % src)
	t += "\n[b]Who saw it[/b] [color=#888](observation)[/color]\n" + ("\n".join(saw.slice(0, 12)) if saw else "[i]nobody recorded as seeing it[/i]") + ("\n... and %d more" % (saw.size() - 12) if saw.size() > 12 else "") + "\n"
	t += "\n[b]Who heard of it[/b] [color=#888](report and rumour)[/color]\n" + ("\n".join(heard.slice(0, 12)) if heard else "[i]nobody recorded as hearing of it[/i]") + ("\n... and %d more" % (heard.size() - 12) if heard.size() > 12 else "") + "\n"
	if other:
		t += "\n[b]Formed a view from it another way[/b]\n" + "\n".join(other.slice(0, 8)) + "\n"
	var fol: Array = followed_by.get(rid, [])
	t += "\n[b]What followed[/b] [color=#888](later records that cite this one as a cause)[/color]\n"
	var shown := 0
	for f in fol:
		var fr: Dictionary = rec_index[f][1]
		if fr["kind"] == "decision" and shown >= 6:
			continue
		t += "- [url=rec:%s]%s[/url] %s: %s\n" % [f, f, fr["kind"], fr["text"]]
		shown += 1
		if shown >= 14:
			t += "... %d in all\n" % fol.size()
			break
	if fol.is_empty():
		t += "[i]no later record cites it[/i]\n"
	t += "\n[b]Evidence, kept apart[/b]\nobserved by %d | reported to %d | believed (held) by %d | cited as cause by %d later records | counterfactually supported: [i]not tested here[/i] (the web viewer runs counterfactuals)" % [saw.size(), heard.size(), held, fol.size()]
	if show_truth:
		t += "\n[color=#e55]%d of these beliefs are false[/color] (truth layer on)" % wrong
	_card("What happened", t)
	selected = ""


# ------------------------------------------------------------------ inspection

func _lab(o: Dictionary) -> String:
	var s := "[color=#888]id[/color] %s\n[color=#888]provenance[/color] %s" % [o["id"], o["provenance"]]
	if o.has("placed_by"):
		s += " (position: %s)" % o["placed_by"]
	s += "\n[color=#888]coverage[/color] %s" % o["coverage"]
	if o.has("coverage_note"):
		s += "\n[i]%s[/i]" % o["coverage_note"]
	s += "\n[color=#888]source[/color] %s" % o["source"]
	return s


func _last_record(id: String) -> Dictionary:
	for k in range(unit, u0 - 1, -1):
		var recs: Array = months.get(str(k), {}).get("records", [])
		for i in range(recs.size() - 1, -1, -1):
			if id in recs[i].get("objects", []) and recs[i]["kind"] != "decision":
				return recs[i]
	return {}


func _oname(id: String) -> String:
	if objs.has(id):
		return String(objs[id].get("name", objs[id]["kind"] + " " + id))
	return id


func _pname(pid) -> String:
	if pid == null:
		return "?"
	return people[pid]["name"] if people.has(pid) else str(pid)


func select(id: String) -> void:
	selected = id
	menu = ""
	if not dev:
		if people.has(id):
			_person_card(id)
		elif objs.has(id):
			_place_card(id)
		return
	var t := ""
	if people.has(id):
		var p: Dictionary = people[id]
		var s: Dictionary = st_people.get(id, {})
		t = "[b]%s[/b] (person)\n[color=#888]id[/color] %s\nprovenance simulated, coverage partially causal\n" % [p["name"], id]
		var hk: String = _look_kind(id, s.get("household", p["household"]))
		t += "%s, age %d [color=#888](simulated)[/color]\nlooks: %s\n" % ["woman" if p["sex"] == "f" else "man", int(_age(id)), Figures.describe(id, p["sex"], _age(id), hk)]
		t += "household %s%s%s\n" % [s.get("household", p["household"]), ", dead" if s.get("dead", false) else "", ", away" if s.get("away", false) else ""]
		if located.has(id):
			t += "this %s: [b]%s[/b] (%s, [url=rec:%s]%s[/url])\n" % ["week" if week_count > 0 else "month", _oname(located[id][0]), located[id][2], located[id][1], located[id][1]]
		elif week_count > 0 and _resident(id) != "":
			t += "this week: in [b]%s[/b] [color=#888](residence recorded by the simulation; where in it, and the route, are not simulated: drawn at home)[/color]\n" % _oname(_resident(id))
		elif week_count > 0:
			t += "this week: [i]not represented[/i] (dead or gone)\n"
		else:
			t += "this month: [i]whereabouts not simulated[/i]; drawn faded at home (renderer-derived)\n"
		t += "\n[b]What they believe[/b] (their own view%s)\n" % (", with the engine's truth" if show_truth else "")
		var bl: Dictionary = st_beliefs.get(id, {})
		for tag in bl:
			var b: Dictionary = bl[tag]
			if not String(tag).begins_with("danger") and not String(tag).begins_with("right") and b["confidence"] < 0.3:
				continue
			t += "- %s [color=#888](%.2f, %s, %s, [/color][url=rec:%s]%s[/url][color=#888])[/color]" % [b["text"], b["confidence"], "held" if b["accepted"] else "doubted", str(b["source"]), b["record"], b["record"]]
			if show_truth and b.get("true") == false:
				t += " [color=#e55]false[/color]"
			t += "\n"
		t += "\n[b]What happened to them or by them[/b] [color=#888](records naming them, latest first)[/color]\n"
		var n := 0
		for k in range(unit, u0 - 1, -1):
			var recs: Array = months.get(str(k), {}).get("records", [])
			for i in range(recs.size() - 1, -1, -1):
				var r: Dictionary = recs[i]
				if r["kind"] != "decision" and (r.get("actor") == id or r.get("target") == id):
					t += "- [url=rec:%s]%s[/url] %s\n" % [r["id"], r["kind"], r["text"]]
					n += 1
				if n >= 10:
					break
			if n >= 10:
				break
		if n == 0:
			t += "[i]none yet[/i]\n"
	elif objs.has(id):
		var o: Dictionary = objs[id]
		t = "[b]%s[/b] (%s)\n%s\n" % [o.get("name", id), o["kind"], _lab(o)]
		if o["kind"] in ["house", "hall"]:
			var b: Dictionary = st_build.get(id, {})
			t += "\n[b]Now[/b]: %s, %d at home [color=#888](%s)[/color]\n" % [b.get("occupancy", "lived in"), int(b.get("at_home", 0)), b.get("basis", "")]
			if b.has("state"):
				t += "state: [b]%s[/b]" % b["state"]
				if b.get("work") != null:
					t += ", %d of %d days-of-work demands done" % [int(b["work"][0]), int(b["work"][1])]
				if b.get("shelters"):
					t += ", the lord lets tenants shelter their beasts inside"
				t += "\nlast change: [url=rec:%s]%s[/url]\n" % [b["last_record"], b["last_record"]]
			var hid: String = o.get("household", "")
			var mem := []
			for pid in people:
				var s2: Dictionary = st_people.get(pid, {})
				if s2.get("household", people[pid]["household"]) == hid and not s2.get("dead", false):
					mem.append("[url=%s]%s[/url]" % [pid, people[pid]["name"]])
			t += "household %s: %s\n" % [hid, ", ".join(mem) if mem else "nobody"]
			for wv in st_watches:
				if hid in wv["covers"]:
					t += "covered by %s's watch (%s)\n" % [_pname(wv["protector"]), wv["id"]]
		elif o["kind"] == "parcel":
			var pc: Dictionary = st_parcels.get(id, {})
			t += "\n[b]Now[/b]: %s acres, owner %s, held by %s\n" % [pc.get("acres", o["acres"]), pc.get("owner", o["owner"]), pc.get("possessor", o["possessor"])]
		elif o["kind"] == "road":
			t += "\n[b]Simulated wildness[/b] %.2f  [color=#888](a rule: robbery chance)[/color]\n[b]Woodland along it[/b] %.2f [color=#888](generated to match)[/color]\n" % [o["wild"], o["wood_share"]]
			var tag := "danger:r:" + id
			var held := 0
			var doubted := 0
			var srcs := {}
			for pid in st_beliefs:
				if st_beliefs[pid].has(tag):
					var b: Dictionary = st_beliefs[pid][tag]
					if b["accepted"]:
						held += 1
					else:
						doubted += 1
					srcs[str(b["source"])] = srcs.get(str(b["source"]), 0) + 1
			t += "[b]Learned fear now[/b]: %d people fear it, %d doubt it; sources %s [color=#888](beliefs, not the rule)[/color]\n" % [held, doubted, str(srcs)]
			var robbed := 0
			for k in range(u0, unit + 1):
				for r in months.get(str(k), {}).get("records", []):
					if r["kind"] == "robbed_on_road" and r.get("route", "") == id:
						robbed += 1
			t += "robberies on it so far: %d\n" % robbed
		var lr := _last_record(id)
		if lr:
			t += "\n[b]Last record touching it[/b]: [url=rec:%s]%s[/url] (%s)\n%s\n" % [lr["id"], lr["id"], lr["kind"], lr["text"]]
	_set_info(t)


func _pick(screen: Vector2) -> void:
	## Picks in screen space, so a finger on a roof finds the house: people first, then buildings and places,
	## then roads, the river and fields under the finger.
	var reach := 26.0 * ui_scale
	var best := ""
	var bd := reach
	for pid in pnodes:
		var n: Node3D = pnodes[pid]
		if n.visible and not cam.is_position_behind(n.position):
			var d := cam.unproject_position(n.position + Vector3(0, 0.9, 0)).distance_to(screen)
			if d < bd:
				bd = d
				best = pid
	if best != "":
		select(best)
		return
	bd = reach * 1.4
	for id in objs:
		var o: Dictionary = objs[id]
		if not o.has("pos") or o["kind"] == "place":
			continue
		var c := cam.unproject_position(P(o["pos"][0], o["pos"][1], 3.0))
		var r := 0.0
		if o.has("size"):
			var e := cam.unproject_position(P(o["pos"][0] + float(o["size"][0]) / 2.0, o["pos"][1], 3.0))
			r = c.distance_to(e)
		var d := maxf(0.0, c.distance_to(screen) - r)
		if d < bd:
			bd = d
			best = id
	if best != "":
		select(best)
		return
	var from := cam.project_ray_origin(screen)
	var dir := cam.project_ray_normal(screen)
	if absf(dir.y) < 1e-6:
		return
	var hit := from + dir * (-from.y / dir.y)
	var x := hit.x + W / 2.0
	var y := -hit.z + H / 2.0
	var per_px := cam_size / get_viewport().get_visible_rect().size.y
	bd = reach * per_px
	for id in objs:
		var o: Dictionary = objs[id]
		var d := INF
		if o["kind"] == "road" or o["kind"] == "river":
			var pts: Array = o["points"]
			for i in range(pts.size() - 1):
				var q := Geometry2D.get_closest_point_to_segment(Vector2(x, y), Vector2(pts[i][0], pts[i][1]), Vector2(pts[i + 1][0], pts[i + 1][1]))
				d = min(d, q.distance_to(Vector2(x, y)))
		elif o.has("polygon"):
			var poly := PackedVector2Array()
			for c in o["polygon"]:
				poly.append(Vector2(c[0], c[1]))
			if Geometry2D.is_point_in_polygon(Vector2(x, y), poly):
				d = bd * 0.9
		elif o["kind"] == "place":
			d = Vector2(o["pos"][0], o["pos"][1]).distance_to(Vector2(x, y)) * 0.5
		if d < bd:
			bd = d
			best = id
	if best != "":
		select(best)


# ------------------------------------------------------------------ UI and input

func _ui() -> void:
	## The presentation layer. The map fills the screen; a slim top bar holds the date and season, time controls and
	## the menus (Your life, People, World, Chronicle); a card opens only when something is chosen; a strip at the
	## bottom shows what was recorded this week. Ids, provenance, the truth layer and the gaps list live in the
	## developer drawer (Dev), closed by default. Works with a mouse, a keyboard or a touch screen.
	ui_layer = CanvasLayer.new()
	add_child(ui_layer)
	var th := _theme()
	ui_top = PanelContainer.new()
	ui_top.theme = th
	ui_top.add_theme_stylebox_override("panel", _box(Color(0.12, 0.09, 0.06, 0.88), 0, 0.0))
	ui_layer.add_child(ui_top)
	ui_bar = HFlowContainer.new()
	ui_bar.add_theme_constant_override("h_separation", 6)
	ui_bar.add_theme_constant_override("v_separation", 4)
	ui_top.add_child(ui_bar)
	var title := Label.new()
	title.text = String(objs[places[0]].get("name", "")) if places.size() == 1 else "The region"
	title.add_theme_font_size_override("font_size", 22)
	title.custom_minimum_size.y = 36
	title.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	ui_bar.add_child(title)
	ui_month = Label.new()
	ui_month.custom_minimum_size = Vector2(210, 36)
	ui_month.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	ui_month.add_theme_color_override("font_color", Color(0.86, 0.80, 0.66))
	ui_bar.add_child(ui_month)
	_btn("‹", "Back a week (Left)", func(): _step(-1))
	ui_play = _btn("Play", "Play or pause (Space)", func(): _toggle_play())
	_btn("›", "On a week (Right)", func(): _step(1))
	ui_speed = _btn("1×", "Speed", func(): _cycle_speed())
	_btn("Your life", "The life you follow: character, family, work", func(): _menu("life"))
	_btn("People", "The community and its households", func(): _menu("people"))
	_btn("World", "Places, who rules, what has happened", func(): _menu("world"))
	_btn("Chronicle", "Everything recorded so far, latest first", func(): _menu("chronicle"))
	ui_caption = Label.new()
	ui_caption.theme = th
	ui_caption.add_theme_color_override("font_color", Color(0.97, 0.94, 0.86))
	ui_caption.add_theme_color_override("font_outline_color", Color(0.10, 0.08, 0.05, 0.85))
	ui_caption.add_theme_constant_override("outline_size", 6)
	ui_caption.add_theme_font_size_override("font_size", 17)
	ui_layer.add_child(ui_caption)
	ui_dev = _btn("Dev", "Developer drawer: ids, provenance, truth layer, what is not simulated", func(): _toggle_dev())
	ui_right = PanelContainer.new()
	ui_right.theme = th
	ui_layer.add_child(ui_right)
	var col := VBoxContainer.new()
	ui_right.add_child(col)
	var head := HBoxContainer.new()
	col.add_child(head)
	ui_card_title = Label.new()
	ui_card_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	ui_card_title.add_theme_font_size_override("font_size", 21)
	ui_card_title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	head.add_child(ui_card_title)
	var close := Button.new()
	close.text = "×"
	close.tooltip_text = "Close"
	close.custom_minimum_size = Vector2(40, 36)
	close.focus_mode = Control.FOCUS_NONE
	close.pressed.connect(func(): _close_card())
	head.add_child(close)
	ui_info = _rich(col)
	ui_bottom = PanelContainer.new()
	ui_bottom.theme = th
	ui_bottom.add_theme_stylebox_override("panel", _box(Color(0.12, 0.09, 0.06, 0.78), 7, 0.0))
	ui_layer.add_child(ui_bottom)
	ui_events = _rich(ui_bottom)
	ui_right.visible = false
	get_viewport().size_changed.connect(_layout)
	_layout()


func _box(bg: Color, radius: int, border: float) -> StyleBoxFlat:
	var b := StyleBoxFlat.new()
	b.bg_color = bg
	b.set_corner_radius_all(radius)
	if border > 0.0:
		b.set_border_width_all(int(border))
		b.border_color = Color(0.72, 0.58, 0.32, 0.75)
	b.content_margin_left = 10
	b.content_margin_right = 10
	b.content_margin_top = 7
	b.content_margin_bottom = 7
	b.shadow_color = Color(0, 0, 0, 0.25)
	b.shadow_size = 4 if radius > 0 else 0
	return b


func _theme() -> Theme:
	## The look of panels and buttons: dark walnut panels, a thin gilt edge, parchment text and Alegreya type
	## (SIL Open Font Licence, fonts/OFL.txt). Renderer-only.
	var t := Theme.new()
	var serif: FontFile = load("res://fonts/Alegreya.ttf")
	var sans: FontFile = load("res://fonts/AlegreyaSans-Regular.ttf")
	var bold: FontFile = load("res://fonts/AlegreyaSans-Bold.ttf")
	t.default_font = sans
	t.default_font_size = 16
	var ink := Color(0.95, 0.90, 0.78)
	t.set_stylebox("panel", "PanelContainer", _box(Color(0.14, 0.11, 0.08, 0.90), 7, 1.0))
	t.set_font("normal_font", "RichTextLabel", sans)
	t.set_font("bold_font", "RichTextLabel", bold)
	t.set_font("italics_font", "RichTextLabel", serif)
	t.set_color("default_color", "RichTextLabel", ink)
	t.set_font_size("normal_font_size", "RichTextLabel", 16)
	t.set_font_size("bold_font_size", "RichTextLabel", 16)
	t.set_font("font", "Label", serif)
	t.set_font_size("font_size", "Label", 17)
	t.set_color("font_color", "Label", Color(0.98, 0.92, 0.76))
	t.set_font("font", "Button", bold)
	t.set_font_size("font_size", "Button", 15)
	for k in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color"]:
		t.set_color(k, "Button", ink)
	t.set_stylebox("normal", "Button", _box(Color(0.26, 0.19, 0.12, 0.95), 6, 0.0))
	t.set_stylebox("hover", "Button", _box(Color(0.38, 0.28, 0.17, 0.95), 6, 0.0))
	t.set_stylebox("pressed", "Button", _box(Color(0.52, 0.38, 0.18, 0.95), 6, 0.0))
	t.set_stylebox("focus", "Button", StyleBoxEmpty.new())
	var grab := StyleBoxFlat.new()
	grab.bg_color = Color(0.72, 0.58, 0.32, 0.7)
	grab.set_corner_radius_all(3)
	t.set_stylebox("grabber", "VScrollBar", grab)
	t.set_stylebox("grabber_highlight", "VScrollBar", grab)
	t.set_stylebox("scroll", "VScrollBar", StyleBoxEmpty.new())
	return t


func _rich(parent: Control) -> RichTextLabel:
	var sc := ScrollContainer.new()
	sc.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	sc.size_flags_vertical = Control.SIZE_EXPAND_FILL
	parent.add_child(sc)
	var r := RichTextLabel.new()
	r.bbcode_enabled = true
	r.fit_content = true
	r.scroll_active = false
	r.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	r.meta_clicked.connect(_on_record)
	r.meta_underlined = false
	sc.add_child(r)
	return r


func _btn(text: String, tip: String, f: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.tooltip_text = tip
	b.custom_minimum_size = Vector2(40, 36)
	b.focus_mode = Control.FOCUS_NONE
	b.pressed.connect(f)
	b.set_meta("long", text)
	ui_bar.add_child(b)
	return b


func _narrow() -> bool:
	var v := get_viewport().get_visible_rect().size / ui_scale
	return v.x < 900.0


func _layout() -> void:
	var px := get_viewport().get_visible_rect().size
	ui_scale = clampf(DisplayServer.screen_get_scale(), 1.0, 3.0)
	if OS.has_feature("web"):
		ui_scale = clampf(float(JavaScriptBridge.eval("window.devicePixelRatio || 1")), 1.0, 3.0)
	if args.has("uiscale"):
		ui_scale = float(args["uiscale"])
	ui_layer.scale = Vector2(ui_scale, ui_scale)
	var v := px / ui_scale
	cam.keep_aspect = Camera3D.KEEP_WIDTH if v.x < v.y else Camera3D.KEEP_HEIGHT
	var short := {"Your life": "Life", "Chronicle": "Annals", "Play": "▶"}
	for b in ui_bar.get_children():
		if b is Button and b.has_meta("long") and b != ui_play and b != ui_speed and b != ui_dev:
			b.text = short.get(b.get_meta("long"), b.get_meta("long")) if v.x < 600.0 else b.get_meta("long")
	ui_play.text = ("||" if playing else "▶") if v.x < 600.0 else ("Pause" if playing else "Play")
	ui_dev.visible = v.x >= 600.0 or dev          # on a phone the drawer opens from World
	ui_month.custom_minimum_size.x = 0.0 if v.x < 600.0 else 210.0
	ui_top.position = Vector2.ZERO
	ui_top.size = Vector2(v.x, 0)
	ui_top.custom_minimum_size.x = v.x
	var top_h: float = ui_top.get_combined_minimum_size().y
	ui_caption.position = Vector2(12, top_h + 6)
	var open := ui_right.visible
	if _narrow():
		var h := (v.y - top_h) * 0.5
		ui_right.position = Vector2(0, v.y - h)
		ui_right.size = Vector2(v.x, h)
		ui_bottom.visible = not open
		ui_bottom.position = Vector2(6, v.y - 96)
		ui_bottom.size = Vector2(v.x - 12, 90)
		covered_px = ((h if open else 96.0) - top_h) * ui_scale
	else:
		ui_right.position = Vector2(v.x - 396, top_h + 10)
		ui_right.size = Vector2(388, minf(v.y - top_h - 20, 720))
		ui_bottom.visible = true
		ui_bottom.position = Vector2(10, v.y - 128)
		ui_bottom.size = Vector2(minf(v.x - (420 if open else 20), 640), 118)
		covered_px = 0.0
	for p in [ui_right, ui_bottom]:
		var sc: ScrollContainer = _scroll_of(p)
		sc.custom_minimum_size = p.size - Vector2(24, 60 if p == ui_right else 16)
		(sc.get_child(0) as Control).custom_minimum_size.x = p.size.x - 30
	_place_camera()


func _scroll_of(p: Control) -> ScrollContainer:
	for c in p.get_children():
		if c is ScrollContainer:
			return c
		for d in c.get_children():
			if d is ScrollContainer:
				return d
	return null


func _card(title: String, t: String) -> void:
	## Opens the context card. Developer details (ids, provenance) appear only with the drawer open.
	ui_card_title.text = title
	ui_info.text = t
	_scroll_of(ui_right).scroll_vertical = 0
	if not ui_right.visible:
		ui_right.visible = true
		_layout()


func _set_info(t: String) -> void:
	_card("Developer" if dev else "", t)


func _close_card() -> void:
	ui_right.visible = false
	selected = ""
	menu = ""
	_layout()
	_people()


func _toggle_play() -> void:
	playing = not playing
	ui_play.text = ("||" if playing else "▶") if _narrow() else ("Pause" if playing else "Play")


func _cycle_speed() -> void:
	speed = (speed + 1) % SPEEDS.size()
	ui_speed.text = ["1×", "2×", "5×"][speed]


func _toggle_truth() -> void:
	show_truth = not show_truth
	_apply()
	if menu == "dev":
		_menu("dev")


func _toggle_dev() -> void:
	dev = not dev
	ui_dev.text = "Dev on" if dev else "Dev"
	if dev:
		_menu("dev")
	elif selected != "":
		select(selected)
	else:
		_close_card()


func _show_gaps() -> void:
	dev = true
	ui_dev.text = "Dev on"
	_menu("dev")


func _gaps_text() -> String:
	var t := "[b]Not simulated yet, so not drawn as if it were[/b]\n"
	for g in world["meta"].get("missing", []):
		t += "- [b]%s[/b]: %s [color=#888](%s)[/color]\n" % [g["what"], g["now"], g["owner"]]
	t += "\n[b]Drawn by the renderer, not the simulation[/b]\n"
	for g in world["meta"].get("renderer_derived", []):
		t += "- %s\n" % g
	t += "- people's clothes, faces and hair (seeded from their id)\n"
	return t


const SEASONS := ["Winter", "Winter", "Spring", "Spring", "Spring", "Summer", "Summer", "Summer", "Autumn", "Autumn", "Autumn", "Winter"]
const MONTHS := ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
const SPEEDS := [0.7, 0.35, 0.12]
const CLASS_WORD := {"lord": "the lord's household", "villein": "a villein household", "free": "a free household",
	"bordar": "a bordar household", "cottar": "a cottar household", "slave": "an unfree household"}
const CLASS_HEAD := {"lord": "The lord's household", "free": "Free households", "villein": "Villeins",
	"bordar": "Bordars", "cottar": "Cottars", "slave": "The unfree"}
const CLASS_ORDER := ["lord", "free", "villein", "bordar", "cottar", "slave"]
const ACT_WORD := {"fields": "working the family's strips", "demesne": "working on the lord's demesne",
	"oversee": "overseeing work on the demesne", "gather_fuel": "gathering fuel in the woods",
	"animals": "with the animals on the common", "fish": "fishing in the stream", "forage": "foraging in the woods",
	"mill": "at the mill", "hunt": "hunting in the woods", "rest": "resting", "housework": "at home"}


func _date_text() -> String:
	var mo := unit % 12
	var s := "%s %d · %s" % [SEASONS[mo], unit / 12, MONTHS[mo]]
	if week_count > 0:
		var wn := 1
		for k in range(week - 1, -1, -1):
			if int(weeks["weeks"][k]["unit"]) != unit:
				break
			wn += 1
		s += ", week %d" % wn
		if not _today().is_empty():
			s += " · %s %02d:%02d" % [DAY_NAMES[day], int(hour), int(fmod(hour, 1.0) * 60.0)]
	return s


func _hh_class(hid: String) -> String:
	for h in world.get("households", []):
		if h["id"] == hid:
			return String(h.get("class", ""))
	return ""


func _members(hid: String) -> Array:
	var out := []
	for pid in people:
		var s2: Dictionary = st_people.get(pid, {})
		if s2.get("household", people[pid]["household"]) == hid and not s2.get("dead", false) and _age(pid) >= 0.0:
			out.append(pid)
	out.sort_custom(func(a, b): return _age(a) > _age(b))
	return out


func _plink(pid: String) -> String:
	return "[url=%s][color=#e9c98c]%s[/color][/url]" % [pid, _pname(pid)]


func _doing(pid: String) -> String:
	## This week's work and place, in words, from the simulation's weekly record.
	if located.has(pid) and located[pid][0] != "away":
		var act := String(located[pid][1]).get_slice(":", 3)
		var w: String = ACT_WORD.get(act, act.replace("_", " "))
		var o: Dictionary = objs.get(located[pid][0], {})
		if o.get("kind", "") == "parcel" and o.has("field"):
			w += " in the " + String(o["field"])
		return w
	if week_count > 0 and _resident(pid) != "":
		return "at home"
	if week_count > 0:
		return "gone"
	return "whereabouts not recorded"


func _life_lines(pid: String, nmax: int) -> String:
	var t := ""
	var n := 0
	for k in range(unit, u0 - 1, -1):
		var recs: Array = months.get(str(k), {}).get("records", [])
		for i in range(recs.size() - 1, -1, -1):
			var r: Dictionary = recs[i]
			if k == unit and week_count > 0 and r.get("week") != null and int(r["week"]) > int(weeks["weeks"][week]["week"]):
				continue
			if r.get("actor") == pid or r.get("target") == pid:
				t += "· [url=rec:%s]%s[/url]\n" % [r["id"], r["text"]]
				n += 1
			if n >= nmax:
				return t
	return t if t else "[i]nothing recorded yet[/i]\n"


func _person_card(id: String) -> void:
	var p: Dictionary = people[id]
	var s: Dictionary = st_people.get(id, {})
	var hid: String = s.get("household", p["household"])
	var cls := _hh_class(hid)
	var t := "%s, %d · %s\n" % ["Woman" if p["sex"] == "f" else "Man", int(_age(id)), CLASS_WORD.get(cls, "a household")]
	if s.get("dead", false):
		t += "[i]Dead.[/i]\n"
	elif s.get("away", false):
		t += "[i]Gone from the village.[/i]\n"
	else:
		t += "This week: [b]%s[/b]\n" % _doing(id)
	var b: Dictionary = st_build.get(house_of.get(hid, "bld:" + hid), {})
	if b.has("land"):
		t += "Household: %s acres, %d animals\n" % [str(b["land"]), int(b.get("animals", 0))]
	var fam := []
	for m in _members(hid):
		if m != id:
			fam.append(_plink(m))
	t += "Lives with: %s\n" % (", ".join(fam) if fam else "nobody")
	t += "[color=#bba]Looks: %s[/color]\n" % Figures.describe(id, p["sex"], _age(id), _look_kind(id, hid))
	t += _today_strip(id)
	t += "\n[url=live:%s][color=#e9c98c]» Follow this life[/color][/url]\n" % id if you != id else "\n[i]This is the life you follow.[/i]\n"
	t += "\n[b]Their life so far[/b]\n" + _life_lines(id, 8)
	_card(p["name"], t)


func _caption() -> void:
	## "Tuesday morning: 31 in the fields, 12 at home, 2 on the road": counts of where the day plans put people
	## this hour, the same people the map draws (and those indoors asleep at home). Empty without a planned day.
	if ui_caption == null:
		return
	var today := _today()
	var dl: Array = daylight.get("%d:%d" % [week, day], [])
	if today.is_empty() or dl.is_empty():
		ui_caption.text = ""
		return
	var rise: float = dl[0]
	var set_: float = dl[1]
	var noon := (rise + set_) / 2.0
	var part := "night"
	if hour >= rise - 1.0 and hour < rise + 1.0:
		part = "dawn"
	elif hour >= rise + 1.0 and hour < noon - 1.0:
		part = "morning"
	elif hour >= noon - 1.0 and hour < noon + 1.0:
		part = "midday"
	elif hour >= noon + 1.0 and hour < set_ - 0.5:
		part = "afternoon"
	elif hour >= set_ - 0.5 and hour < set_ + 2.5:
		part = "evening"
	var n := {}
	var order := ["in the fields", "at home", "asleep", "on the road", "at the mill", "at the forge", "at church", "in the wood", "elsewhere", "away"]
	for pid in today:
		if st_people.get(pid, {}).get("dead", false):
			continue
		var e := _plan_entry(pid)
		if e.is_empty():
			continue
		var k: String = objs.get(e["place"], {}).get("kind", "")
		var w := "elsewhere"
		match e["verb"]:
			"sleeping": w = "asleep"
			"travelling": w = "on the road"
			"away": w = "away"
			_:
				if k == "parcel": w = "in the fields"
				elif k in ["house", "hall", "toft"]: w = "at home"
				elif k == "mill": w = "at the mill"
				elif k == "smithy": w = "at the forge"
				elif k in ["church", "churchyard"]: w = "at church"
				elif k == "woodland": w = "in the wood"
		n[w] = n.get(w, 0) + 1
	var bits := []
	for w in order:
		if n.has(w):
			bits.append("%d %s" % [n[w], w])
	ui_caption.text = "%s %s: %s" % [DAY_NAMES[day], part, ", ".join(bits)]
	ui_caption.position = Vector2(12, maxf(ui_top.size.y, ui_top.get_combined_minimum_size().y) + 6)


func _today_strip(id: String) -> String:
	## The person's planned day, as the simulation planned it: each stretch of the day, where, doing what, with whom.
	## The current stretch is bold. These are the record's facts; what the person knew of others' days is not shown.
	var es: Array = _today().get(id, [])
	if es.is_empty():
		return ""
	var t := "\n[b]Today, %s[/b] [color=#888](the simulation's plan for the day)[/color]\n" % DAY_NAMES[day]
	for e in es:
		var verb: String = e["verb"]
		var what: String = String(e.get("activity", "")).replace("_", " ")
		var line := "%s–%s  %s" % [_clock(float(e["start"])), _clock(float(e["end"])), verb]
		if what != "":
			line += " (%s)" % what
		if verb == "travelling":
			line += " to %s" % _place_name(String(e["place"]), id)
		elif verb != "away":
			line += " at %s" % _place_name(String(e["place"]), id)
		var tg: String = String(e.get("target", ""))
		if people.has(tg):
			line += ", with %s" % _plink(tg)
		if hour >= float(e["start"]) and hour < float(e["end"]):
			line = "[b]%s[/b]" % line
		t += "· " + line + "\n"
	return t


func _clock(h: float) -> String:
	return "%02d:%02d" % [int(h), int(fmod(h, 1.0) * 60.0)]      # a day's end shows as 24:00


func _place_name(oid: String, pid: String) -> String:
	var o: Dictionary = objs.get(oid, {})
	var k: String = o.get("kind", "")
	if k in ["house", "hall"]:
		if o.get("household", "") == st_people.get(pid, {}).get("household", people[pid]["household"]):
			return "home"
		var mem := _members(String(o.get("household", "")))
		return "the house of %s" % (_pname(mem[0]) if mem else "nobody")
	if k == "toft":
		return "the yard at home"
	if k == "parcel":
		return "a strip in the %s" % o.get("field", "fields")
	if o.has("name"):
		return String(o["name"])
	return k.replace("_", " ") if k != "" else oid


func _place_card(id: String) -> void:
	var o: Dictionary = objs[id]
	var name: String = o.get("name", "")
	var t := ""
	var here := []
	for pid in located:
		if located[pid][0] == id:
			here.append(pid)
	if o["kind"] in ["house", "hall"]:
		var hid: String = o.get("household", "")
		var b: Dictionary = st_build.get(id, {})
		var mem := _members(hid)
		name = "Home of %s" % (_pname(mem[0]) if mem else "nobody")
		t += "%s, %s\n" % [CLASS_WORD.get(_hh_class(hid), "a household").capitalize(), b.get("occupancy", "lived in")]
		if b.has("land"):
			t += "%s acres in the fields, %d animals\n" % [str(b["land"]), int(b.get("animals", 0))]
		t += "\n[b]Household[/b]\n"
		for m in mem:
			t += "· %s, %d: %s\n" % [_plink(m), int(_age(m)), _doing(m)]
	elif o["kind"] == "parcel":
		var who: String = o.get("possessor", "")
		var mem := _members(who)
		name = "A strip in the %s" % o.get("field", "fields") if o.has("field") else "A field"
		t += "%s acres, held by %s\n" % [str(o.get("acres", "?")), ("the household of " + _plink(mem[0])) if mem else ("the lord's demesne" if o["provenance"] == "world-generated" else who)]
	else:
		if name == "":
			name = {"church": "The church", "mill": "The mill", "common": "The common", "stream": "The stream",
				"green": "The green", "road": "A road", "river": "The river"}.get(o["kind"], o["kind"].capitalize())
		if o.has("coverage_note"):
			t += "%s\n" % String(o["coverage_note"]).capitalize()
	if here:
		t += "\n[b]Here this week[/b]\n"
		for pid in here.slice(0, 20):
			t += "· %s, %s\n" % [_plink(pid), _doing(pid)]
	var lr := _last_record(id)
	if lr:
		t += "\n[b]Last recorded here[/b]\n[url=rec:%s]%s[/url]\n" % [lr["id"], lr["text"]]
	_card(name, t)


func _menu(which: String) -> void:
	menu = which
	selected = ""
	var t := ""
	var title := ""
	match which:
		"life":
			title = "Your life"
			if you == "" or not people.has(you):
				t = "You have not chosen a life yet. Tap anyone on the map, or pick someone here, and choose [i]Follow this life[/i]. Everyone in the village is simulated the same way; what differs is what they hold.\n\n"
				for c in CLASS_ORDER:
					for h in world.get("households", []):
						if h.get("class") == c:
							var mem := _members(h["id"])
							if mem:
								t += "· %s: %s\n" % [CLASS_WORD[c], _plink(mem[0])]
								break
			else:
				var p: Dictionary = people[you]
				var hid: String = st_people.get(you, {}).get("household", p["household"])
				title = p["name"]
				t = "[b]Character[/b]\n%s, %d, of %s\n" % ["Woman" if p["sex"] == "f" else "Man", int(_age(you)), CLASS_WORD.get(_hh_class(hid), "a household")]
				t += "\n[b]Family[/b]\n"
				for m in _members(hid):
					if m != you:
						t += "· %s, %d\n" % [_plink(m), int(_age(m))]
				var b: Dictionary = st_build.get(house_of.get(hid, "bld:" + hid), {})
				t += "\n[b]Work and possessions[/b]\nThis week: %s\n" % _doing(you)
				if b.has("land"):
					t += "%s acres, %d animals\n" % [str(b["land"]), int(b.get("animals", 0))]
				t += "\n[b]Your chronicle[/b]\n" + _life_lines(you, 12)
		"people":
			title = "People"
			t = "[b]Community[/b]: %d households\n" % world.get("households", []).size()
			for c in CLASS_ORDER:
				var rows := []
				for h in world.get("households", []):
					if h.get("class") == c:
						var mem := _members(h["id"])
						if mem:
							rows.append("%s (%d)" % [_plink(mem[0]), mem.size()])
				if rows:
					t += "\n[b]%s[/b]\n%s\n" % [CLASS_HEAD[c], ", ".join(rows)]
		"world":
			title = "World"
			t = "[b]Places[/b]\n"
			for id in ["village", "bld:church", "bld:mill", "common", "stream", "woods:edge"]:
				if objs.has(id):
					t += "· [url=go:%s][color=#e9c98c]%s[/color][/url]\n" % [id, {"village": "The village", "bld:church": "The church", "bld:mill": "The mill", "common": "The common", "stream": "The stream", "woods:edge": "The woods"}[id]]
			t += "· [url=go:region][color=#e9c98c]The whole manor[/color][/url]\n"
			for h in world.get("households", []):
				if h.get("class") == "lord":
					var mem := _members(h["id"])
					if mem:
						t += "\n[b]Who rules[/b]\nThe manor's lord: %s\n" % _plink(mem[0])
			t += "\n[b]Events[/b]\nSee the [url=menu:chronicle][color=#e9c98c]Chronicle[/color][/url].\n"
			t += "\n[url=dev:open][color=#a89a80]Developer drawer: ids, provenance, what is not simulated[/color][/url]\n"
		"chronicle":
			title = "Chronicle"
			var n := 0
			for k in range(unit, u0 - 1, -1):
				var recs: Array = months.get(str(k), {}).get("records", [])
				var lines := ""
				for i in range(recs.size() - 1, -1, -1):
					var r: Dictionary = recs[i]
					if r["kind"] == "decision":
						continue
					if k == unit and week_count > 0 and r.get("week") != null and int(r["week"]) > int(weeks["weeks"][week]["week"]):
						continue
					lines += "· [url=rec:%s]%s[/url]\n" % [r["id"], r["text"]]
					n += 1
				if lines:
					t += "[b]%s %d[/b]\n%s\n" % [MONTHS[k % 12], k / 12, lines]
				if n > 80:
					break
			if t == "":
				t = "[i]Nothing recorded yet.[/i]"
		"dev":
			title = "Developer drawer"
			t = "[url=dev:truth]Truth layer: %s[/url]  ·  ids and provenance on cards: on\n\n" % ("on" if show_truth else "off")
			t += "Keys: Space play · Left/Right week · Up/Down month · 0 whole map · G this drawer · T truth · Q/E turn\n\n"
			t += _gaps_text()
	_card(title, t)


func _on_record(m) -> void:
	var id := str(m)
	if id.begins_with("rec:"):
		var rid := id.trim_prefix("rec:")
		story(rid)
		if rec_index.has(rid):
			var os: Array = rec_index[rid][1].get("objects", [])
			if os.size() > 0 and objs.has(os[0]) and objs[os[0]].has("pos"):
				focus(os[0])
	elif id.begins_with("live:"):
		you = id.trim_prefix("live:")
		cam_follow = true
		_menu("life")
	elif id.begins_with("go:"):
		focus(id.trim_prefix("go:"))
	elif id.begins_with("menu:"):
		_menu(id.trim_prefix("menu:"))
	elif id == "dev:open":
		_toggle_dev()
	elif id == "dev:truth":
		_toggle_truth()
	else:
		select(id)


func _pan(rel: Vector2) -> void:
	var k := cam_size / (get_viewport().get_visible_rect().size.x if cam.keep_aspect == Camera3D.KEEP_WIDTH else get_viewport().get_visible_rect().size.y)
	var right := cam.global_transform.basis.x
	var fwd := Vector3(-cam.global_transform.basis.z.x, 0, -cam.global_transform.basis.z.z).normalized()
	cam_target += (-right * rel.x + fwd * rel.y * 1.4) * k
	cam_follow = false
	_place_camera()


func _zoom(f: float) -> void:
	cam_size = clampf(cam_size * f, 25.0, 7000.0)
	_place_camera()


func _unhandled_input(ev: InputEvent) -> void:
	if ev is InputEventKey and ev.pressed:
		match ev.keycode:
			KEY_SPACE: _toggle_play()
			KEY_RIGHT: _step(1)
			KEY_LEFT: _step(-1)
			KEY_UP: _step_month(1)
			KEY_DOWN: _step_month(-1)
			KEY_T: _toggle_truth()
			KEY_0: focus("region")
			KEY_G: _show_gaps()
			KEY_1, KEY_2, KEY_3, KEY_4:
				var k: int = ev.keycode - KEY_1
				if k < places.size():
					focus(places[k])
	elif ev is InputEventScreenTouch:
		if ev.pressed:
			touches[ev.index] = ev.position
		else:
			touches.erase(ev.index)
		if touches.size() > 1:
			dragged = true             # a pinch is never a tap
	elif ev is InputEventScreenDrag:
		if touches.size() >= 2 and touches.has(ev.index):
			var ids := touches.keys()
			var a: Vector2 = touches[ids[0]]
			var b: Vector2 = touches[ids[1]]
			var d0 := a.distance_to(b)
			var m0 := (a + b) / 2.0
			touches[ev.index] = ev.position
			a = touches[ids[0]]
			b = touches[ids[1]]
			if d0 > 1.0 and a.distance_to(b) > 1.0:
				_zoom(d0 / a.distance_to(b))
			_pan((a + b) / 2.0 - m0)
		elif touches.has(ev.index):
			touches[ev.index] = ev.position
	elif ev is InputEventMagnifyGesture:
		_zoom(1.0 / ev.factor)
	elif ev is InputEventPanGesture:
		_pan(-ev.delta * 8.0)
	elif ev is InputEventMouseButton:
		if ev.pressed and ev.button_index == MOUSE_BUTTON_WHEEL_UP:
			_zoom(0.85)
		elif ev.pressed and ev.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_zoom(1.0 / 0.85)
		elif ev.button_index == MOUSE_BUTTON_LEFT:
			if ev.pressed:
				press_at = ev.position
				dragged = touches.size() > 1
			else:
				if not dragged and press_at != Vector2.INF and ev.position.distance_to(press_at) < 14.0 * ui_scale:
					_pick(ev.position)
				press_at = Vector2.INF
				dragged = false
	elif ev is InputEventMouseMotion:
		if ev.button_mask & (MOUSE_BUTTON_MASK_RIGHT | MOUSE_BUTTON_MASK_MIDDLE):
			_pan(ev.relative)
		elif ev.button_mask & MOUSE_BUTTON_MASK_LEFT and press_at != Vector2.INF and touches.size() < 2:
			if dragged or ev.position.distance_to(press_at) >= 14.0 * ui_scale:
				dragged = true
				_pan(ev.relative)


func _process(delta: float) -> void:
	if ui_caption and ui_caption.position.y < ui_top.size.y + 6:   # the top bar's height is known only once drawn
		ui_caption.position.y = ui_top.size.y + 6
	if not args.has("shot"):
		RenderingServer.global_shader_parameter_set("clock", Time.get_ticks_msec() / 1000.0)
	var pan := Vector3.ZERO
	var turn := 0.0
	if Input.is_key_pressed(KEY_Q): turn += 1.0
	if Input.is_key_pressed(KEY_E): turn -= 1.0
	if turn != 0.0:
		cam_yaw += turn * delta * 1.2
		_place_camera()
	if Input.is_key_pressed(KEY_A): pan.x -= 1
	if Input.is_key_pressed(KEY_D): pan.x += 1
	if Input.is_key_pressed(KEY_W): pan.z -= 1
	if Input.is_key_pressed(KEY_S): pan.z += 1
	if pan != Vector3.ZERO:
		var r := cam.global_transform.basis.x
		var f := Vector3(-cam.global_transform.basis.z.x, 0, -cam.global_transform.basis.z.z).normalized()
		cam_target += (r * pan.x - f * pan.z) * cam_size * delta * 0.6
		cam_follow = false
		_place_camera()
	elif cam_follow and pnodes.has(you) and drawn.get(you, {}).get("pos", Vector3(INF, 0, 0)).x != INF:
		var to: Vector3 = drawn[you]["pos"]          # ease after the followed life, never snap
		if cam_target.distance_to(to) > 0.5:
			cam_target = cam_target.lerp(to, 1.0 - exp(-2.5 * delta))
			_place_camera()
	if playing and not _today().is_empty():   # inside a planned day: the clock runs by the hour
		hour += delta * HOURS_PER_SEC[speed]
		if hour >= 24.0:
			hour -= 24.0
			day += 1
			if day > 6:
				day = 0
				_step(1)
		_people()
		ui_month.text = _date_text()
	elif playing:
		play_acc += delta
		if play_acc > (SPEEDS[speed] if week_count > 0 else 0.8):
			play_acc = 0.0
			_step(1)


func _bench(extra: int) -> void:
	## Cost test only (--bench=N, with --people=figures|sprites): adds N copies of the village's living people,
	## spread round the view centre, then times frames and prints one JSON line. The copies are labelled
	## renderer-only, are never written anywhere and never appear without --bench.
	var src: Array = []
	for pid in pnodes:
		if pnodes[pid].visible:
			src.append(pid)
	if args.has("isolate"):          # people's own cost: hide the land, buildings and trees for the timing
		var keep := {}
		for pid in pnodes:
			keep[pnodes[pid]] = true
		for c in get_children():
			if c is Node3D and not keep.has(c) and c != sprites and not (c is Camera3D or c is Light3D or c is WorldEnvironment):
				c.visible = false
	var t0 := Time.get_ticks_usec()
	var made := []
	for k in extra:
		var pid: String = src[k % src.size()]
		var sex: String = people[pid]["sex"]
		var hk: String = hh_kind.get(st_people.get(pid, {}).get("household", people[pid]["household"]), "")
		var a := float(k) * 2.39996
		var r := 4.0 + 2.2 * sqrt(float(k))
		var pos := cam_target + Vector3(cos(a) * r, 0.0, sin(a) * r)
		pos.y = ground_at(pos)
		var bid := "bench:%d" % k
		if sprites:
			sprites.rows[bid] = sprites.order.size()
			sprites.order.append(bid)
			var rr := Figures.recipe(pid, sex, _age(pid), hk)
			sprites.body_of[bid] = sprites.body_of[pid]
			sprites.tall_of[bid] = sprites.tall_of[pid]
			for i in SpritePeople.SLOTS.size():
				sprites.pal.set_pixel(i + 1, sprites.rows[bid], sprites.pal.get_pixel(i + 1, sprites.rows[pid]))
			for i in range(14, sprites.pal.get_width()):
				sprites.pal.set_pixel(i, sprites.rows[bid], sprites.pal.get_pixel(i, sprites.rows[pid]))
			sprites.place(bid, pos, true, 0.0, FIG_SCALE)
			sprites.dirty = true
		else:
			var n := Figures.build(pid, sex, _age(pid), hk)
			_tag(n, "", "renderer-only bench copy")
			n.position = pos
			n.rotation.y = float(hash(bid) % 628) / 100.0
			n.scale = Vector3.ONE * FIG_SCALE
			add_child(n)
			made.append(n)
	if sprites:
		sprites.commit()
	var build_ms := (Time.get_ticks_usec() - t0) / 1000.0
	print("BENCH built %d in %.1f ms" % [extra, build_ms])
	for i in 5:
		await get_tree().process_frame
	var n_frames := int(args.get("frames", "30"))
	var times := []
	var last := Time.get_ticks_usec()
	for i in n_frames:
		RenderingServer.global_shader_parameter_set("clock", float(i) / 30.0)
		await RenderingServer.frame_post_draw
		var now := Time.get_ticks_usec()
		times.append((now - last) / 1000.0)
		last = now
	times.sort()
	var vp := get_viewport().get_visible_rect()
	var on_screen := 0
	var spots: Array = []
	for pid in src:
		spots.append(pnodes[pid].position)
	for k in extra:
		var a := float(k) * 2.39996
		var r := 4.0 + 2.2 * sqrt(float(k))
		spots.append(cam_target + Vector3(cos(a) * r, 0.0, sin(a) * r))
	for p in spots:     # feet positions inside the viewport: not a pixel visibility count (edges, occlusion)
		if not cam.is_position_behind(p) and vp.has_point(cam.unproject_position(p)):
			on_screen += 1
	var out := {"mode": "sprites" if sprites else "figures", "people_in_scene": src.size() + extra, "anchors_on_screen": on_screen, "build_ms": snappedf(build_ms, 0.1),
		"frame_ms_median": snappedf(times[n_frames / 2], 0.01), "frame_ms_p90": snappedf(times[n_frames * 9 / 10], 0.01),
		"draw_calls": Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME),
		"objects": Performance.get_monitor(Performance.RENDER_TOTAL_OBJECTS_IN_FRAME),
		"primitives": Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME),
		"video_mem_mb": snappedf(Performance.get_monitor(Performance.RENDER_VIDEO_MEM_USED) / 1048576.0, 0.1),
		"texture_mem_mb": snappedf(Performance.get_monitor(Performance.RENDER_TEXTURE_MEM_USED) / 1048576.0, 0.1),
		"buffer_mem_mb": snappedf(Performance.get_monitor(Performance.RENDER_BUFFER_MEM_USED) / 1048576.0, 0.1),
		"static_mem_mb": snappedf(Performance.get_monitor(Performance.MEMORY_STATIC) / 1048576.0, 0.1),
		"nodes": Performance.get_monitor(Performance.OBJECT_NODE_COUNT), "cam_size": cam_size,
		"gpu": RenderingServer.get_video_adapter_name(), "gpu_vendor": RenderingServer.get_video_adapter_vendor(),
		"viewport": [int(vp.size.x), int(vp.size.y)]}
	print("BENCH " + JSON.stringify(out))
	if args.has("shot"):
		get_viewport().get_texture().get_image().save_png(args["shot"])
	get_tree().quit()
