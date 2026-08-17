// three@0.128 ships no type declarations and @types/three is not
// installed in this legacy toolchain. Declare the module as `any` so
// imports compile; the 3D code accesses only the stable API surface
// (WebGLRenderer, Scene, PerspectiveCamera, PlaneGeometry,
// BufferGeometry, Line, MeshBasicMaterial, Color).
declare module "three";