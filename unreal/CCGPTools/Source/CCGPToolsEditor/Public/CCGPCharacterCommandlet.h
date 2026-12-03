#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "CCGPCharacterCommandlet.generated.h"

/**
 * Sets a character blueprint up for SKM_CCGP_Base with a Body_Sex value:
 *   UnrealEditor-Cmd.exe <project> -run=CCGPCharacter [-Blueprint=/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter]
 *                        [-BodySex=1.0]
 * - the Mesh component uses /Game/CCGP/SKM_CCGP_Base (the animation blueprint is kept)
 * - an instance-editable float variable BodySex (0..1, default -BodySex), category CCGP
 * - Construction Script: Mesh -> Set Morph Target ("Body_Sex", BodySex); earlier Set Morph Target calls there are
 *   replaced. The mesh's post-process blueprint moves the joints with it.
 * The editor must be closed while it runs.
 */
UCLASS()
class UCCGPCharacterCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	UCCGPCharacterCommandlet();
	virtual int32 Main(const FString& Params) override;
};
