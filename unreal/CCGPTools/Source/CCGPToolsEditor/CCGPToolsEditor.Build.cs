using UnrealBuildTool;

public class CCGPToolsEditor : ModuleRules
{
	public CCGPToolsEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "AnimGraph", "CCGPTools" });
		PrivateDependencyModuleNames.AddRange(new string[] { "UnrealEd", "Kismet", "Slate", "SlateCore", "PropertyEditor", "ImageCore", "ToolMenus", "InputCore", "LevelEditor", "WorkspaceMenuStructure", "BlueprintGraph", "AnimGraphRuntime", "AssetTools", "MaterialEditor", "SkeletalMeshUtilitiesCommon", "TargetPlatform", "Json", "RHI", "HairStrandsCore", "OptimusCore", "ComputeFramework", "Chaos", "PhysicsUtilities", "MeshUtilitiesCommon" });
	}
}
