// A field strip: crop rows along the strip and a season colour from the simulated month. Renderer-only: the
// simulation holds the parcel, its holder and acres, not what grows in it this month.
shader_type spatial;
render_mode diffuse_lambert, specular_disabled, cull_disabled;

uniform sampler2D detail : filter_linear_mipmap, repeat_enable;
uniform vec3 crop : source_color = vec3(0.45, 0.55, 0.22);
uniform vec3 soil : source_color = vec3(0.40, 0.30, 0.20);
uniform float rows = 30.0;
uniform float growth = 0.6;   // 0 bare soil .. 1 full crop
uniform float tone = 0.0;

void fragment() {
	float r = 0.5 + 0.5 * sin(UV.x * rows * 6.2831);
	float n = texture(detail, UV * vec2(3.0, 9.0) + tone).r;
	float cover = clamp(growth * (0.7 + 0.6 * n) + (r - 0.5) * (1.0 - growth) * 0.9, 0.0, 1.0);
	vec3 c = mix(soil * (0.85 + 0.25 * r), crop * (0.85 + 0.25 * n), cover);
	c *= 0.93 + 0.14 * tone;
	// a darker margin where the plough turned
	vec2 e = min(UV, 1.0 - UV);
	c *= 0.82 + 0.18 * smoothstep(0.0, 0.04, min(e.x, e.y));
	ALBEDO = c;
}
