"""Layer berry sphere colliders and visible outlines over the existing 3dgrut scene.

The supplied normalization maps COLMAP coordinates to fVDB coordinates. Its
inverse places the reconstructed berries into the existing raw-coordinate scene.
The source scene, visual splat, and triangle mesh are referenced without edits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--spheres', required=True)
    ap.add_argument('--normalization', required=True)
    ap.add_argument('--cameras', required=True, help='NPZ camera metadata saved from this fVDB PLY')
    ap.add_argument('--camera-id-offset', type=int, default=-1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    source, output = Path(a.scene).resolve(), Path(a.out).resolve()
    if source == output or output.exists():
        raise ValueError('Use a new output path to preserve existing scenes')
    spheres = json.loads(Path(a.spheres).read_text())
    N = np.load(a.normalization)
    raw_from_fvdb = np.linalg.inv(N)
    if not np.allclose(N[:3, :3].T @ N[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError('This integration expects a rigid normalization; scale calibration needs explicit handling')
    base = Usd.Stage.Open(str(source))
    if not base.GetPrimAtPath('/World/Scene/Splat'):
        raise ValueError('Expected the visual splat under /World/Scene/Splat')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths.append(str(source))
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    # The mesh remains a collider, but should not obscure the neural rendering.
    UsdGeom.Imageable(stage.OverridePrim('/World/Scene/Colliders')).MakeInvisible()
    parent = UsdGeom.Xform.Define(stage, '/World/Scene/Berries')
    parent.AddTransformOp().Set(Gf.Matrix4d(raw_from_fvdb.T.tolist()))
    parent.GetPrim().SetCustomDataByKey('sourceSpheres', str(Path(a.spheres).resolve()))
    colliders = UsdGeom.Xform.Define(stage, '/World/Scene/Berries/Colliders')
    UsdGeom.Imageable(colliders).MakeInvisible()
    material = UsdShade.Material.Define(stage, '/World/Scene/Berries/OutlineMaterial')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, .55, .02))
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, .55, .02))
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    points, counts, widths = [], [], []
    angle = np.linspace(0, 2 * np.pi, 49)
    for i, record in enumerate(spheres):
        c, radius = np.asarray(record['centre'], float), float(record['radius'])
        if c.shape != (3,) or not np.isfinite(c).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError(f'Invalid sphere {i}')
        sphere = UsdGeom.Sphere.Define(stage, f'{colliders.GetPath()}/Berry_{i:04d}')
        sphere.CreateRadiusAttr(radius)
        sphere.AddTranslateOp().Set(Gf.Vec3d(*c))
        prim = sphere.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        prim.CreateAttribute('berry:nViews', Sdf.ValueTypeNames.Int).Set(record['n_views'])
        prim.CreateAttribute('berry:spread', Sdf.ValueTypeNames.Float).Set(record['spread'])
        # Three great circles make the collider extent visible without replacing
        # the splat's grape appearance with opaque solid balls.
        for axes in [(0, 1), (0, 2), (1, 2)]:
            circle = np.repeat(c[None], len(angle), axis=0)
            circle[:, axes[0]] += radius * np.cos(angle)
            circle[:, axes[1]] += radius * np.sin(angle)
            points.extend(circle)
            counts.append(len(angle))
            widths.append(radius * .045)
    curves = UsdGeom.BasisCurves.Define(stage, '/World/Scene/Berries/Outlines')
    curves.CreateTypeAttr('linear')
    curves.CreateWrapAttr('nonperiodic')
    curves.CreateCurveVertexCountsAttr(counts)
    curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)))
    curves.CreateWidthsAttr(widths)
    curves.SetWidthsInterpolation('uniform')
    curves.CreateDisplayColorAttr([Gf.Vec3f(1, .55, .02)])
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)
    cameras = np.load(a.cameras)
    ids = {int(v): k for k, v in enumerate(cameras['image_ids'])}
    for frame in [60, 120, 180, 237, 300]:
        k = ids.get(frame + a.camera_id_offset)
        if k is None:
            continue
        C = raw_from_fvdb @ cameras['camera_to_world_matrices'][k] @ np.diag([1, -1, -1, 1])
        h, w = cameras['image_sizes'][k]
        K = cameras['projection_matrices'][k]
        camera = UsdGeom.Camera.Define(stage, f'/World/InspectionCameras/frame{frame:05d}')
        camera.AddTransformOp().Set(Gf.Matrix4d(C.T.tolist()))
        camera.CreateFocalLengthAttr(35)
        camera.CreateHorizontalApertureAttr(float(35 * w / K[0, 0]))
        camera.CreateVerticalApertureAttr(float(35 * h / K[1, 1]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(.001, 1000))
    stage.GetRootLayer().Save()
    print(f'Wrote {output}: {len(spheres)} static sphere colliders, visible outlines, five inspection cameras')


if __name__ == '__main__':
    main()
