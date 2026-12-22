class_name Figures
## Seeded figures for people. Renderer-only recipe: the seed is the person's id, so the same person always looks
## the same, in every view and every run. What a figure shows of the simulation: sex, age (from birth unit),
## household kind (dyed cloth only for the simulation's lordly wealth band; apron, hammer, rod or spear only for a simulated trade or office), and nothing else. Clothes, faces and hair are invented
## here and labelled so; they carry no simulated meaning.

const UNDYED := [Color(0.56, 0.51, 0.42), Color(0.41, 0.33, 0.25), Color(0.46, 0.44, 0.40), Color(0.50, 0.38, 0.28),
	Color(0.36, 0.38, 0.30), Color(0.30, 0.27, 0.23)]
const DYED := [Color(0.58, 0.18, 0.14), Color(0.22, 0.30, 0.50), Color(0.66, 0.56, 0.22), Color(0.30, 0.42, 0.26)]
const SKIN := [Color(0.93, 0.78, 0.66), Color(0.86, 0.68, 0.54), Color(0.78, 0.60, 0.46), Color(0.70, 0.52, 0.40)]
const HAIR := [Color(0.20, 0.14, 0.10), Color(0.38, 0.25, 0.14), Color(0.62, 0.45, 0.24), Color(0.55, 0.28, 0.14),
	Color(0.12, 0.10, 0.09)]

static var _mats := {}


static func _mat(c: Color) -> StandardMaterial3D:
	var k := c.to_html()
	if not _mats.has(k):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.95
		_mats[k] = m
	return _mats[k]


static func _part(parent: Node3D, mesh: Mesh, col: Color, at: Vector3, rot := Vector3.ZERO) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = _mat(col)
	mi.position = at
	mi.rotation = rot
	parent.add_child(mi)
	return mi


static func _cyl(top: float, bottom: float, h: float) -> CylinderMesh:
	var c := CylinderMesh.new()
	c.top_radius = top
	c.bottom_radius = bottom
	c.height = h
	c.radial_segments = 8
	c.rings = 1
	return c


static func _ball(r: float, hscale := 1.0) -> SphereMesh:
	var s := SphereMesh.new()
	s.radius = r
	s.height = r * 2.0 * hscale
	s.radial_segments = 10
	s.rings = 5
	return s


## The recipe as data, so the inspection panel can say exactly what was invented.
static func recipe(pid: String, sex: String, age: float, household_kind: String) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash(pid)
	var lord := household_kind == "lordship"
	var cloth: Color = (DYED[rng.randi() % DYED.size()] if lord else UNDYED[rng.randi() % UNDYED.size()])
	var under: Color = UNDYED[rng.randi() % UNDYED.size()].darkened(0.15)
	var skin: Color = SKIN[rng.randi() % SKIN.size()]
	var hair: Color = HAIR[rng.randi() % HAIR.size()]
	if age >= 50.0:
		hair = hair.lerp(Color(0.78, 0.78, 0.76), clampf((age - 45.0) / 25.0, 0.0, 0.9))
	var head := ""
	var r := rng.randf()
	if sex == "f":
		head = "veil" if age >= 15.0 and r < 0.75 else ("hood" if r < 0.85 else "bare")
	else:
		head = "hood" if r < 0.35 else ("cap" if r < 0.55 else ("straw hat" if r < 0.7 else "bare"))
	if age < 12.0 and head != "bare" and rng.randf() < 0.6:
		head = "bare"
	var tall := (1.70 if sex == "m" else 1.60) * rng.randf_range(0.94, 1.06)
	if age < 18.0:
		tall *= clampf(0.45 + 0.031 * age, 0.45, 1.0)
	return {"cloth": cloth, "under": under, "skin": skin, "hair": hair, "head": head, "height": tall,
		"stoop": 0.18 if age >= 62.0 else 0.0, "dress": sex == "f", "lord": lord}


static func gear_of(look: Dictionary) -> String:
	## Tools and marks of a trade or office, from the simulated occupation and office in the appearance recipe.
	if look.get("office", "") == "reeve":
		return "reeve"
	var occ: String = str(look.get("occupation", ""))
	return occ if occ in ["smith", "miller", "retainer"] else ""


static func add_gear(root: Node3D, gear: String) -> void:
	## Drawn in front (-z) and at the right hand. Renderer-only shapes for simulated trades and offices.
	if gear == "" or root.get_child_count() == 0:
		return
	var body: Node3D = root.get_child(0)
	var wood := Color(0.42, 0.30, 0.18)
	var iron := Color(0.32, 0.32, 0.34)
	match gear:
		"smith":
			_part(body, _box(Vector3(0.36, 0.72, 0.04)), Color(0.30, 0.20, 0.13), Vector3(0, 0.78, -0.2))
			_part(body, _cyl(0.02, 0.02, 0.36), wood, Vector3(0.27, 0.62, -0.05))
			_part(body, _box(Vector3(0.14, 0.07, 0.07)), iron, Vector3(0.27, 0.45, -0.05))
		"miller":
			_part(body, _box(Vector3(0.38, 0.8, 0.04)), Color(0.93, 0.91, 0.85), Vector3(0, 0.76, -0.2))
			_part(body, _ball(0.118, 0.6), Color(0.93, 0.91, 0.85), Vector3(0, 1.58, 0))
		"reeve":
			_part(body, _cyl(0.022, 0.026, 1.75), wood, Vector3(0.3, 0.88, -0.05))
		"retainer":
			_part(body, _cyl(0.02, 0.024, 2.3), wood, Vector3(0.3, 1.12, -0.05))
			_part(body, _cyl(0.0, 0.04, 0.2), iron, Vector3(0.3, 2.35, -0.05))


static func _box(size: Vector3) -> BoxMesh:
	var b := BoxMesh.new()
	b.size = size
	return b


static func build(pid: String, sex: String, age: float, household_kind: String) -> Node3D:
	var rc := recipe(pid, sex, age, household_kind)
	var root := Node3D.new()
	var body := Node3D.new()
	root.add_child(body)
	var s: float = rc["height"] / 1.7
	body.scale = Vector3(s, s, s)
	body.rotation.x = -rc["stoop"]
	var cloth: Color = rc["cloth"]
	if rc["dress"]:
		_part(body, _cyl(0.17, 0.27, 1.22), cloth, Vector3(0, 0.61, 0))
	else:
		_part(body, _cyl(0.055, 0.05, 0.62), rc["under"], Vector3(-0.09, 0.31, 0))
		_part(body, _cyl(0.055, 0.05, 0.62), rc["under"], Vector3(0.09, 0.31, 0))
		_part(body, _cyl(0.17, 0.23, 0.72), cloth, Vector3(0, 0.95, 0))
	_part(body, _cyl(0.045, 0.05, 0.58), cloth.darkened(0.08), Vector3(-0.21, 1.03, 0), Vector3(0, 0, -0.12))
	_part(body, _cyl(0.045, 0.05, 0.58), cloth.darkened(0.08), Vector3(0.21, 1.03, 0), Vector3(0, 0, 0.12))
	_part(body, _ball(0.105, 1.15), rc["skin"], Vector3(0, 1.48, 0))
	match rc["head"]:
		"hood":
			_part(body, _ball(0.135, 1.2), cloth.darkened(0.2), Vector3(0, 1.5, -0.02))
			_part(body, _cyl(0.12, 0.24, 0.16), cloth.darkened(0.2), Vector3(0, 1.32, 0))
		"veil":
			_part(body, _ball(0.125, 1.25), Color(0.90, 0.88, 0.82), Vector3(0, 1.5, -0.025))
			_part(body, _cyl(0.1, 0.19, 0.22), Color(0.90, 0.88, 0.82), Vector3(0, 1.34, -0.03))
		"cap":
			_part(body, _ball(0.112, 0.7), rc["hair"], Vector3(0, 1.52, 0))
			_part(body, _cyl(0.08, 0.115, 0.09), cloth.darkened(0.3), Vector3(0, 1.6, 0))
		"straw hat":
			_part(body, _ball(0.112, 0.7), rc["hair"], Vector3(0, 1.52, 0))
			_part(body, _cyl(0.22, 0.22, 0.02), Color(0.78, 0.68, 0.40), Vector3(0, 1.57, 0))
			_part(body, _cyl(0.08, 0.11, 0.1), Color(0.78, 0.68, 0.40), Vector3(0, 1.62, 0))
		_:
			_part(body, _ball(0.112, 0.8), rc["hair"], Vector3(0, 1.53, -0.01))
	return root


static func describe(pid: String, sex: String, age: float, household_kind: String) -> String:
	var rc := recipe(pid, sex, age, household_kind)
	return "%s, %s cloth, %s [color=#888](renderer-only, seeded from the id; height and grey hair follow simulated age, dyed cloth only for the simulation's lordly wealth band; apron, hammer, rod or spear only for a simulated trade or office)[/color]" % [
		"long gown" if rc["dress"] else "tunic and hose", "dyed" if rc["lord"] else "undyed", rc["head"]]
