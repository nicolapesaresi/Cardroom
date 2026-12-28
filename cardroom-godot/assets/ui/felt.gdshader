shader_type canvas_item;
// Felt: lighter in the middle, darker at the edges, with a little grain.

uniform vec3 felt : source_color = vec3(0.137, 0.396, 0.2);
uniform float centre = 1.12;  // brightness in the middle
uniform float edge = 0.72;    // and in the corners
uniform float grain = 0.035;

float hash(vec2 p) {
	vec3 q = fract(vec3(p.xyx) * 0.1031);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}

void fragment() {
	float light = mix(centre, edge, smoothstep(0.1, 1.0, length(UV - 0.5) * 1.414));
	vec2 pixel = floor(FRAGCOORD.xy);
	// single pixels, and short fibres both ways
	float noise = hash(pixel) + hash(floor(pixel / vec2(4.0, 2.0)) + 71.0) + hash(floor(pixel / vec2(2.0, 4.0)) + 153.0);
	COLOR = vec4(felt * light * (1.0 + grain * (noise - 1.5)), 1.0);
}
