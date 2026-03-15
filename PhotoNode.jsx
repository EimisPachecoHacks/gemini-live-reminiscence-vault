/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/
import { useLoader, useFrame } from "@react-three/fiber";
import { Billboard, Text } from "@react-three/drei";
import { useRef, useState, useEffect } from "react";
import { TextureLoader, MathUtils } from "three";
import { setTargetImage } from "./actions";

const thumbHeight = 16;
const thumbWidth = 16;

export default function PhotoNode({
  id,
  url,
  fullUrl,
  x = 0,
  y = 0,
  z = 0,
  highlight,
  dim,
  xRayMode,
  description,
}) {
  const groupRef = useRef();
  const matRef = useRef();

  const texture = useLoader(TextureLoader, url);

  // Progressive loading: swap to full-res when focused
  const [fullTexture, setFullTexture] = useState(null);
  const fullTexRef = useRef(null);

  useEffect(() => {
    if (highlight && fullUrl && !fullTexRef.current) {
      const loader = new TextureLoader();
      loader.load(fullUrl, (tex) => {
        fullTexRef.current = tex;
        setFullTexture(tex);
      });
    }
    if (!highlight && fullTexRef.current) {
      fullTexRef.current.dispose();
      fullTexRef.current = null;
      setFullTexture(null);
    }
  }, [highlight, fullUrl]);

  useEffect(() => {
    return () => {
      if (fullTexRef.current) {
        fullTexRef.current.dispose();
      }
    };
  }, []);

  const activeTexture = fullTexture || texture;
  const targetOpacity = highlight ? 1 : dim ? 0.1 : 1;

  // Smooth animation via useFrame instead of framer-motion-3d
  useFrame(() => {
    if (groupRef.current) {
      groupRef.current.position.x = MathUtils.lerp(groupRef.current.position.x, x * 600, 0.05);
      groupRef.current.position.y = MathUtils.lerp(groupRef.current.position.y, y * 600, 0.05);
      groupRef.current.position.z = MathUtils.lerp(groupRef.current.position.z, z * 600, 0.05);
    }
    if (matRef.current) {
      matRef.current.opacity = MathUtils.lerp(matRef.current.opacity, targetOpacity, 0.1);
    }
  });

  return !texture ? null : (
    <group
      ref={groupRef}
      name={id}
      onClick={(e) => {
        e.stopPropagation();
        setTargetImage(id);
      }}
      position={[x * 600, y * 600, z * 600]}
    >
      <Billboard>
        <mesh scale={[thumbWidth, thumbHeight, 1]}>
          <planeGeometry />
          <meshStandardMaterial
            ref={matRef}
            map={activeTexture}
            transparent
            opacity={targetOpacity}
            color={xRayMode ? "#999" : "#fff"}
          />
        </mesh>
      </Billboard>

      <Billboard>
        <Text
          fontSize={1}
          color="white"
          anchorX="start"
          anchorY="middle"
          position={[-(thumbWidth / 2) + 2, 0, 1]}
          maxWidth={thumbWidth - 4}
          fillOpacity={xRayMode ? 1 : 0}
        >
          {description ? (description.split(".")[0] + ".") : "Photo"}
        </Text>
      </Billboard>
    </group>
  );
}
