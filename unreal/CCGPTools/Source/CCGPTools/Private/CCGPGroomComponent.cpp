#include "CCGPGroomComponent.h"

#include "Animation/MeshDeformerInstance.h"
#include "OptimusDeformerInstance.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(CCGPGroomComponent)

UCCGPGroomComponent::UCCGPGroomComponent(const FObjectInitializer& ObjectInitializer)
	: Super(ObjectInitializer)
{
}

void UCCGPGroomComponent::SetHairValues(float InHairLength, float InBodySex)
{
	HairLength = FMath::Clamp(InHairLength, 0.f, 60.f);
	BodySex = FMath::Clamp(InBodySex, 0.f, 1.f);
	ApplyHairValues();
}

void UCCGPGroomComponent::OnRegister()
{
	Super::OnRegister();
	ApplyHairValues(true);
}

void UCCGPGroomComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	ApplyHairValues();
}

void UCCGPGroomComponent::ApplyHairValues(bool bForce)
{
	// Hair Length: UE's length scale (the strands' points past this fraction of their length are dropped when they
	// are interpolated); the override makes the groom allocate the deformed strands it needs
	const float Scale = FMath::Clamp(HairLength / 60.f, 0.f, 1.f);
	bool bOverride = true, bScaled = true;
	for (const FHairGroupDesc& Desc : GroomGroupsDesc)
	{
		bOverride &= Desc.HairLengthScale_Override;
		bScaled &= Desc.HairLengthScale == Scale;
	}
	if (GroomAsset && GroomGroupsDesc.Num())
	{
		if (!bOverride)
		{
			SetHairLengthScaleEnable(true);
		}
		if (!bScaled)
		{
			SetHairLengthScale(Scale);
		}
	}
	// Body Sex: on the deformer's own instance (the component's is a UOptimusDeformerDynamicInstanceManager)
	UMeshDeformerInstance* Instance = MeshDeformerInstance ? MeshDeformerInstance->GetInstanceForSourceDeformer() : nullptr;
	if (!bForce && Instance == AppliedInstance.Get() && BodySex == AppliedBodySex)
	{
		return;
	}
	AppliedInstance = Instance;
	AppliedBodySex = BodySex;
	if (UOptimusDeformerInstance* Optimus = Cast<UOptimusDeformerInstance>(Instance))
	{
		Optimus->SetFloatVariable(TEXT("BodySex"), FMath::Clamp(BodySex, 0.f, 1.f));
	}
}
