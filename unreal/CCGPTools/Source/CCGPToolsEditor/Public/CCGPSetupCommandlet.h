#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "CCGPSetupCommandlet.generated.h"

/**
 * Imports the CCGP character into the project and sets up the joints that follow Body_Sex.
 *   UnrealEditor-Cmd.exe <project> -run=CCGPSetup [-Output=<folder with the FBX files>]
 * 1. output/base_shared.fbx -> /Game/CCGP/SKM_CCGP_Base (skeleton SK_Mannequin, morph targets), and
 *    output/female_base.fbx -> /Game/CCGP/SKM_CCGP_Female; existing assets are replaced in place, materials are
 *    taken from /Game/CCGP/<slot name>
 * 2. joint offsets (female - male, as local translations of the male skeleton) from the two reference skeletons
 * 3. /Game/CCGP/ABP_CCGP_PostProcess: Input Pose -> CCGP Body Sex (offsets) -> Output Pose
 * 4. SKM_CCGP_Base: Post Process Anim Blueprint = ABP_CCGP_PostProcess; both get SKM_CCGP_Base_PhysicsAsset (generated: capsules on the 22 body bones, so the bounds cover the whole body)
 * The editor must be closed while it runs.
 */
UCLASS()
class UCCGPSetupCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	UCCGPSetupCommandlet();
	virtual int32 Main(const FString& Params) override;
};
