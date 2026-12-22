// Soft contact shadow under a sprite person (renderer-only), so billboards sit on the ground like the 3D figures.
shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled;

void fragment() {
	vec2 d = (UV - 0.5) * 2.0;
	float a = smoothstep(1.0, 0.2, length(d)) * 0.38 * (1.0 - COLOR.a);
	ALBEDO = vec3(0.05, 0.06, 0.03);
	ALPHA = a;
}
