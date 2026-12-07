#pragma once

#include "CoreMinimal.h"
#include "GroomComponent.h"
#include "CCGPGroomComponent.generated.h"

class UMeshDeformerInstance;

/**
 * A groom component that keeps the CCGP hair values and applies them again whenever UE resets them:
 *  - HairLength, through the component's Hair Length Scale (reset when the groom asset changes);
 *  - BodySex, on the hair deformer if DA_CCGP_Hair has one (CCGPSetup -HairDeformer, experimental): UGroomComponent
 *    makes a new deformer instance, with the deformer's default values, when it registers and when its binding has
 *    loaded.
 * It checks them every tick, in the editor too.
 */
UCLASS(ClassGroup = Rendering, meta = (BlueprintSpawnableComponent))
class CCGPTOOLS_API UCCGPGroomComponent : public UGroomComponent
{
	GENERATED_BODY()

public:
	UCCGPGroomComponent(const FObjectInitializer& ObjectInitializer = FObjectInitializer::Get());

	/** Hair length, cm, 0-60: each strand is cut to HairLength / 60 of its length (60: the style as imported). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "CCGP", meta = (ClampMin = "0", ClampMax = "60", UIMin = "0", UIMax = "60"))
	float HairLength = 60.f;

	/** 0 male hair .. 1 female hair: for the hair deformer only (CCGPSetup -HairDeformer). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "CCGP", meta = (ClampMin = "0", ClampMax = "1", UIMin = "0", UIMax = "1"))
	float BodySex = 0.f;

	/** Sets HairLength and BodySex and applies them. */
	UFUNCTION(BlueprintCallable, Category = "CCGP")
	void SetHairValues(float InHairLength, float InBodySex);

	virtual void OnRegister() override;
	virtual void TickComponent(float DeltaTime, enum ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

private:
	/** Applies the length scale if it differs, and BodySex to the deformer instance if it is new or the value changed. */
	void ApplyHairValues(bool bForce = false);

	TWeakObjectPtr<UMeshDeformerInstance> AppliedInstance;
	float AppliedBodySex = -1.f;
};
