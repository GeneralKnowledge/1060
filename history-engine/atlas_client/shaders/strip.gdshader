// A soft-edged ribbon: roads (dirt with ruts), river banks. UV.x runs across, UV.y along (metres / width).
shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, specular_disabled;

uniform sampler2D detail : filter_linear_mipmap, repeat_enable;
uniform vec3 col : source_color = vec3(0.55, 0.45, 0.32);
uniform float ruts = 1.0;
uniform float soft = 0.35;

void fragment() {
	float x = abs(UV.x - 0.5) * 2.0;
	float n = texture(detail, vec2(UV.x * 0.5, UV.y * 0.2)).r;
	vec3 c = col * (0.85 + 0.3 * n);
	c *= 1.0 - ruts * 0.18 * (1.0 - smoothstep(0.0, 0.12, abs(x - 0.45)));
	ALBEDO = c;
	ALPHA = 1.0 - smoothstep(1.0 - soft, 1.0, x + (n - 0.5) * 0.25);
}
