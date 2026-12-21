// River: deep middle, light shallows, moving glints. Renderer-only (the river is world-generated scenery).
shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, specular_schlick_ggx;

uniform sampler2D detail : filter_linear_mipmap, repeat_enable;
global uniform float clock;
uniform vec3 deep : source_color = vec3(0.10, 0.25, 0.36);
uniform vec3 shallow : source_color = vec3(0.30, 0.48, 0.52);

void fragment() {
	float x = abs(UV.x - 0.5) * 2.0;
	float n = texture(detail, vec2(UV.x * 0.7, UV.y * 0.08 - clock * 0.05)).r;
	float m = texture(detail, vec2(UV.x * 1.3 + 0.3, UV.y * 0.15 - clock * 0.09)).r;
	vec3 c = mix(deep, shallow, smoothstep(0.2, 1.0, x));
	c += vec3(0.25) * smoothstep(0.72, 0.9, n * m * 1.6);
	ALBEDO = c;
	ROUGHNESS = 0.25;
	ALPHA = 1.0 - smoothstep(0.82, 1.0, x);
}
