// Fragment shader for instanced photo quads with atlas sampling

precision mediump float;

uniform sampler2D atlasTexture;
uniform vec3 tintColor;  // X-ray tint color

varying vec2 vUv;
varying float vOpacity;
varying float vTintAmount;

void main() {
    vec4 texColor = texture2D(atlasTexture, vUv);

    // Apply X-ray tint: mix toward gray when tintAmount > 0
    vec3 finalColor = mix(texColor.rgb, texColor.rgb * tintColor, vTintAmount);

    gl_FragColor = vec4(finalColor, texColor.a * vOpacity);

    // Discard fully transparent fragments
    if (gl_FragColor.a < 0.01) discard;
}
