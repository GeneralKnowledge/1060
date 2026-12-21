// Trodden ground round a lived-in house: a soft, uneven patch of bare earth. Renderer-only.
shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, specular_disabled;

uniform sampler2D detail : filter_linear_mipmap, repeat_enable;
uniform vec3 col : source_color = vec3(0.50, 0.42, 0.30);
uniform float seed = 0.0;

void fragment() {
	vec2 p = (UV - 0.5) * 2.0;
	float n = texture(detail, UV * 1.5 + seed).r;
	float m = texture(detail, UV * 6.0 + seed * 2.0).r;
	float d = length(p) + (n - 0.5) * 0.6;
	ALBEDO = col * (0.8 + 0.35 * m);
	ALPHA = (1.0 - smoothstep(0.45, 0.95, d)) * 0.85;
}
