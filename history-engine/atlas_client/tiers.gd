extends Node3D
class_name PopulationTiers
## Representation tiers for the population (docs/living-atlas-architecture.md, "Representation tiers").
## Everything here is presentation: which tier draws a person depends on the camera and on a visual-importance
## score, and nothing here feeds back into the simulation. Every tier draws the person at the same position the
## main loop worked out from the feed, in the same cloth colour from the same appearance recipe.
##
##   detailed  - the seeded 3D figure (figures.gd), or the shared-body sprite when --people=sprites
##   distant   - one MultiMesh of plain upright shapes in the person's cloth colour, drawn a few pixels tall
##   marker    - one label per place: how many people are there and what most of them are doing

const NEAR := 450.0       # camera metres up to which everyone is drawn in detail
const BAND := 0.25        # either side of NEAR and FAR, by this fraction, the two tiers cross-fade instead of popping
const FAR := 2600.0       # camera metres from which the everyday population is summarised as place markers
const DISTANT_PX := 10.0   # a distant figure stays about this many pixels tall, whatever the zoom
const BUDGET := 2000      # past this many distant figures, the rest are summarised as markers too

var distant: MultiMeshInstance3D
var markers: Node3D
var tier_of := {}         # person id -> "detailed" | "distant" | "marker" | "hidden" (read by the audit)


func _init() -> void:
	distant = MultiMeshInstance3D.new()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var m := CapsuleMesh.new()
	m.radius = 0.22
	m.height = 1.0
	m.radial_segments = 6
	m.rings = 1
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.material = mat
	mm.mesh = m
	distant.multimesh = mm
	distant.set_meta("atlas_id", "")
	distant.set_meta("atlas_note", "distant figures: one shape per person, positions and cloth from the feed")
	add_child(distant)
	markers = Node3D.new()
	markers.set_meta("atlas_id", "")
	markers.set_meta("atlas_note", "place markers summarising who is where")
	add_child(markers)


static func fade_in(cam_size: float, at: float) -> float:
	## 0 below the band around `at`, 1 above it: how far the farther tier has faded in.
	return clampf((cam_size - at * (1.0 - BAND)) / (at * 2.0 * BAND), 0.0, 1.0)


static func choose(cam_size: float, important: bool) -> String:
	if cam_size < NEAR * (1.0 + BAND) or (important and cam_size < FAR * 2.0):
		return "detailed"                # past NEAR it is fading out while its distant figure fades in
	return "distant" if cam_size < FAR * (1.0 + BAND) or important else "marker"


func update(cam_size: float, px_per_m: float, drawn: Dictionary, important: Dictionary, objects: Dictionary) -> void:
	## drawn: person id -> {pos: Vector3 (INF.x = not drawn), cloth: Color, at: place id, group: where they are
	## summarised (a field, the village street, or the place itself), doing: activity}.
	## Sets tier_of, fills the distant MultiMesh and the place markers. The caller shows or hides detailed figures.
	tier_of.clear()
	var far_people := []
	var by_place := {}
	for pid in drawn:
		var d: Dictionary = drawn[pid]
		if d["pos"].x == INF:
			tier_of[pid] = "hidden"
			continue
		var t := choose(cam_size, important.has(pid))
		if t == "distant" and far_people.size() >= BUDGET and not important.has(pid):
			t = "marker"
		tier_of[pid] = t
		var a_near := fade_in(cam_size, NEAR)
		var a_far := fade_in(cam_size, FAR)
		if t == "distant" or (t == "detailed" and a_near > 0.0 and not important.has(pid)) or (t == "marker" and a_far < 1.0):
			far_people.append(pid)     # inside a fade band the distant figure is drawn too, part transparent
		if t == "marker" or (t == "distant" and a_far > 0.0 and not important.has(pid)):
			var at: String = d.get("group", "")
			if not by_place.has(at):
				by_place[at] = []
			by_place[at].append(pid)
	var mm := distant.multimesh
	mm.instance_count = far_people.size()
	var h := maxf(1.7, DISTANT_PX / maxf(px_per_m, 0.0001))
	for i in far_people.size():
		var d: Dictionary = drawn[far_people[i]]
		var b := Basis().scaled(Vector3(h / 1.7, h, h / 1.7))
		mm.set_instance_transform(i, Transform3D(b, d["pos"] + Vector3(0, h * 0.5, 0)))
		var c: Color = d["cloth"]
		var t2: String = tier_of[far_people[i]]
		if t2 == "detailed":
			c.a = fade_in(cam_size, NEAR)
		elif t2 == "marker":
			c.a = 1.0 - fade_in(cam_size, FAR)
		else:
			c.a = 1.0 if important.has(far_people[i]) else 1.0 - fade_in(cam_size, FAR)
		mm.set_instance_color(i, c)
	for c in markers.get_children():
		c.queue_free()
	for at in by_place:
		var ps: Array = by_place[at]
		var p := Vector3.ZERO           # the marker stands where those people are drawn, at their middle
		for pid in ps:
			p += drawn[pid]["pos"]
		p /= float(ps.size())
		var doing := {}
		for pid in ps:
			var a: String = drawn[pid].get("doing", "")
			doing[a] = doing.get(a, 0) + 1
		var top := ""
		for a in doing:
			if top == "" or doing[a] > doing[top]:
				top = a
		var l := Label3D.new()
		var name: String = at if not objects.has(at) else String(objects[at].get("name", objects[at].get("kind", at)))
		l.set_meta("atlas_id", at if objects.has(at) else "")
		l.set_meta("atlas_note", "how many people the feed puts at this place now, and what most of them are doing")
		l.text = "%s\n%d · %s" % [name, ps.size(), top.replace("_", " ")] if top != "" else "%s\n%d" % [name, ps.size()]
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		l.fixed_size = true
		l.pixel_size = 0.0003
		l.font_size = 22
		l.outline_size = 7
		l.modulate = Color(0.96, 0.92, 0.80, fade_in(cam_size, FAR))
		l.no_depth_test = true
		l.position = p + Vector3(0, 8, 0)
		markers.add_child(l)
