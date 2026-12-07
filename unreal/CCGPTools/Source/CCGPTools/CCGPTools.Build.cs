using UnrealBuildTool;

public class CCGPTools : ModuleRules
{
	public CCGPTools(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
		PrivateDependencyModuleNames.AddRange(new string[] { "HairStrandsCore", "OptimusCore", "ComputeFramework" });
	}
}
