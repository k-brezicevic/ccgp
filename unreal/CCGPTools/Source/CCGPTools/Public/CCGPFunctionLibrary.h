#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "CCGPFunctionLibrary.generated.h"

class UMaterialInstanceDynamic;
class USkeletalMeshComponent;

/**
 * Blueprint helpers for the CCGP character meshes.
 *
 * Expressions: the expression morph targets (ARKit names) also weight the head's wrinkle maps, through the
 * same-named scalar parameters of the Head material (M_CCGP_Skin, Wrinkles on). Animation curves set both by
 * themselves; Set Morph Target only sets the morph target. These set both.
 */
UCLASS()
class CCGPTOOLS_API UCCGPFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Sets the expression morph target Name (an ARKit name such as browInnerUp) to Value and the same-named parameter
	 *  of the mesh's Head material (the wrinkle maps; a dynamic material instance is made for the Head slot if needed) */
	UFUNCTION(BlueprintCallable, Category = "CCGP", meta = (DisplayName = "CCGP Set Expression"))
	static void SetExpression(USkeletalMeshComponent* Mesh, FName Name, float Value);

	/** CCGP Set Expression for each entry (expression name -> value) */
	UFUNCTION(BlueprintCallable, Category = "CCGP", meta = (DisplayName = "CCGP Set Expressions"))
	static void SetExpressions(USkeletalMeshComponent* Mesh, const TMap<FName, double>& Expressions);

	/** The Head slot's material as a dynamic material instance (made if it is not one yet); null without a Head slot */
	UFUNCTION(BlueprintCallable, Category = "CCGP", meta = (DisplayName = "CCGP Head Material"))
	static UMaterialInstanceDynamic* HeadMaterial(USkeletalMeshComponent* Mesh);
};
