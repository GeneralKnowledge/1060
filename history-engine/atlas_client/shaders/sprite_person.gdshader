// One person as a billboard cut from the shared body atlas (sprite_people.gd). The atlas stores, per texel,
// R = shade / 2 and G = colour slot (0 = empty); the colour comes from the person's palette row at draw time.
// INSTANCE_CUSTOM = (body index, palette row, facing in radians, fade 0..1). The idle loop runs on the global
// `clock` (frozen in shot mode), so frames repeat run to run.
shader_type spatial;
render_mode unshaded, cull_disabled, skip_vertex_transform, shadows_disabled;

global uniform float clock;
uniform sampler2D atlas : filter_nearest;
uniform sampler2D palette : filter_nearest;
uniform vec2 cell_px = vec2(32.0, 128.0);
uniform float bodies_per_row = 4.0;
uniform float frames = 4.0;
uniform float foot_px = 12.0;
uniform float brightness = 1.0;
uniform float gamma = 1.0;     // the Compatibility renderer takes these sRGB values as they are (checked against the 3D figures)

varying flat vec4 cd;
varying flat float facing_ix;

void vertex() {
	cd = INSTANCE_CUSTOM;
	float h = length(MODEL_MATRIX[1].xyz);              // metres the whole cell spans for this person
	float w = h * cell_px.x / cell_px.y;
	vec3 feet = MODEL_MATRIX[3].xyz;
	vec3 right = INV_VIEW_MATRIX[0].xyz;
	vec3 up = INV_VIEW_MATRIX[1].xyz;
	float y = (VERTEX.y + 0.5) * h - foot_px / cell_px.y * h;
	vec3 wp = feet + right * VERTEX.x * w + up * y;
	VERTEX = (VIEW_MATRIX * vec4(wp, 1.0)).xyz;
	NORMAL = vec3(0.0, 0.0, 1.0);
	vec3 back = INV_VIEW_MATRIX[2].xyz;                  // from the scene toward the camera
	float cam_yaw = atan(back.x, back.z);
	float rel = cd.z - cam_yaw;
	facing_ix = mod(floor(rel / 0.785398 + 0.5), 8.0);
}

void fragment() {
	float body = cd.x;
	float row = cd.y;
	float frame = mod(floor(clock * 2.5 + row * 0.37), frames);
	vec2 cell = vec2(mod(body, bodies_per_row) * 8.0 + facing_ix, floor(body / bodies_per_row) * frames + frame);
	ivec2 px = ivec2((cell + clamp(UV, 0.0, 0.999)) * cell_px);
	vec4 t = texelFetch(atlas, px, 0);
	int slot = int(t.g * 255.0 + 0.5);
	if (slot == 0) {
		discard;
	}
	// faded = not simulated where they are: dithered see-through, no sorting needed
	const float bayer[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
	ivec2 f = ivec2(FRAGCOORD.xy) % 4;
	if (cd.w > 0.0 && (bayer[f.y * 4 + f.x] + 0.5) / 16.0 < cd.w) {
		discard;
	}
	vec3 c = texelFetch(palette, ivec2(slot, int(row + 0.5)), 0).rgb * (t.r * 2.0);
	ALBEDO = pow(clamp(c * brightness, 0.0, 1.0), vec3(gamma));   // palette and shade are sRGB values
}
