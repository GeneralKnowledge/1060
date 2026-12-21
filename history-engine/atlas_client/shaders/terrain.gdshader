// Terrain: ground type colours (world-generated cells, blended), hillshade from the generated height, fine detail
// noise, a season tint from the simulated month, and a soft paper edge around the map. All renderer-only looks.
shader_type spatial;
render_mode diffuse_lambert, specular_disabled;

uniform sampler2D ground_tex : source_color, filter_linear;
uniform sampler2D shade_tex : filter_linear;
uniform sampler2D wood_tex : filter_linear;
uniform sampler2D detail : filter_linear_mipmap, repeat_enable;
uniform vec2 map_size = vec2(6000.0, 4500.0);
uniform vec3 paper : source_color = vec3(0.86, 0.80, 0.66);
uniform vec3 season_tint = vec3(1.0);
uniform float edge = 260.0;
uniform float canopy = 0.0;   // 1 when zoomed out: woods drawn as tree crowns here instead of single trees

varying vec3 wpos;

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 uv = vec2(wpos.x / map_size.x + 0.5, 0.5 - wpos.z / map_size.y);
	vec3 g = texture(ground_tex, uv).rgb;
	float wood = texture(wood_tex, uv).r;
	float sh = texture(shade_tex, uv).r;
	float n1 = texture(detail, wpos.xz / 37.0).r;
	float n2 = texture(detail, wpos.xz / 311.0).r;
	float n3 = texture(detail, wpos.xz / 6.0).r;
	vec3 col = g * mix(vec3(1.0), season_tint, 0.85 - 0.5 * wood);
	float n4 = texture(detail, wpos.xz / 14.0 + vec2(0.37, 0.71)).r;
	col *= 0.80 + 0.26 * n1 + 0.14 * (n2 - 0.5) + 0.10 * (n3 - 0.5) + 0.08 * (n4 - 0.5);
	// drier, yellower patches in open ground so grass is not one flat colour
	col = mix(col, col * vec3(1.12, 1.02, 0.78), smoothstep(0.55, 0.75, n2) * (1.0 - wood) * 0.6);
	// woodland floor: darker, mottled canopy shadow so woods read as masses from far away
	col = mix(col, col * (0.62 + 0.25 * n3), wood * 0.8);
	if (canopy > 0.5) {
		// crowns: lumpy noise lit from the sun's side (a cheap emboss), only inside woodland
		vec2 q = wpos.xz / 34.0;
		float c0 = texture(detail, q).r;
		float c1 = texture(detail, q + vec2(-0.012, -0.012)).r;
		float c2 = texture(detail, wpos.xz / 140.0 + 0.5).r;
		float lump = smoothstep(0.25, 0.75, c0 * 0.7 + c2 * 0.3);
		vec3 leaf = mix(vec3(0.12, 0.20, 0.07), vec3(0.26, 0.36, 0.12), c2) * season_tint;
		vec3 crown = leaf * (0.55 + 0.9 * lump) + vec3(0.10, 0.10, 0.03) * clamp((c0 - c1) * 14.0, 0.0, 1.0);
		float inside = smoothstep(0.3, 0.65, wood + (c0 - 0.5) * 0.7 + (n2 - 0.5) * 0.3);
		col = mix(col, crown, inside);
	}
	col *= 0.9 + 0.2 * sh;   // the mesh now carries real relief; this only deepens valleys a little
	// paper edge: an uneven border that fades the map into the page
	vec2 d = min(uv, 1.0 - uv) * map_size;
	float e = min(d.x, d.y) + (n2 - 0.5) * 140.0 + (n1 - 0.5) * 40.0;
	float k = smoothstep(0.0, edge, e);
	vec3 ink = paper * 0.78;
	col = mix(mix(paper, ink, smoothstep(-30.0, 0.0, e) * (1.0 - smoothstep(0.0, 22.0, e))), col, k);
	ALBEDO = col;
	ROUGHNESS = 1.0;
}
