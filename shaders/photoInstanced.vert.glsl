// Vertex shader for instanced photo quads with atlas UV mapping and billboarding

// Per-instance attributes
attribute vec2 uvOffset;    // Bottom-left UV of this thumbnail in the atlas
attribute float opacity;    // Per-instance opacity (0-1)
attribute float tintAmount; // X-ray mode tint strength (0 or 1)

// Uniforms
uniform vec2 uvScale;       // Size of one thumbnail in UV space (1/32, 1/32)

// Varyings
varying vec2 vUv;
varying float vOpacity;
varying float vTintAmount;

void main() {
    vOpacity = opacity;
    vTintAmount = tintAmount;

    // Map unit quad UVs (0-1) to the atlas sub-region
    // Flip V because atlas is top-to-bottom but PlaneGeometry UV Y=0 is bottom
    vec2 atlasUv = vec2(uv.x, 1.0 - uv.y);
    vUv = uvOffset + atlasUv * uvScale;

    // Transform instance position through the full model matrix
    // (includes parent group rotation/translation for gestures)
    vec4 instanceWorld = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);

    // Billboard: extract camera-right and camera-up from the view matrix
    vec3 cameraRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
    vec3 cameraUp    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);

    // Billboard the quad: orient to face camera
    // position.x/y already in [-8, 8] range (PlaneGeometry 16x16)
    vec3 worldPos = instanceWorld.xyz
        + cameraRight * position.x
        + cameraUp * position.y;

    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
