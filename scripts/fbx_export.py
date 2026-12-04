"""FBX export in the UE5 Mannequin conventions (build_rig.py, build_eyes.py)."""
import bpy


def export_ue_fbx(ob, arm, path):
    """FBX in the Mannequin's own conventions (as UE exports SKM_Manny_Simple): Z up, front -Y, centimetres with unit
    scale 1, and an identity transform on the "root" node. The default Blender export (Y up, metres x 100) gives the
    root node a -90 deg X rotation, which UE keeps in the mesh's reference pose: animations override it, but the
    template's foot IK rig reads reference transforms, and the legs turned 90 deg in game.
    Changes the open file (scales everything to cm), so call it after saving the .blend."""
    ob.parent = None
    for x in bpy.context.scene.objects:
        x.select_set(x in (ob, arm))
    bpy.context.view_layer.objects.active = arm
    for x in (ob, arm):
        x.scale = (100.0, 100.0, 100.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.parent = arm
    ob.matrix_parent_inverse.identity()
    bpy.context.scene.unit_settings.scale_length = 0.01
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"ARMATURE", "MESH"},
                             add_leaf_bones=False, bake_anim=False, apply_scale_options="FBX_SCALE_NONE",
                             global_scale=1.0, axis_forward="Y", axis_up="Z", mesh_smooth_type="FACE",
                             use_armature_deform_only=False)
