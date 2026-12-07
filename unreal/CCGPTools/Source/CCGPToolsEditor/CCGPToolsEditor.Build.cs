using UnrealBuildTool;

public class CCGPToolsEditor : ModuleRules
{
	public CCGPToolsEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "AnimGraph", "CCGPTools" });
		PrivateDependencyModuleNames.AddRange(new string[] { "UnrealEd", "BlueprintGraph", "AnimGraphRuntime", "AssetTools", "MaterialEditor", "SkeletalMeshUtilitiesCommon", "TargetPlatform", "Json", "RHI", "HairStrandsCore", "OptimusCore", "ComputeFramework", "Chaos" });
	}
}
