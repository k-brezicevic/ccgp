#include "CCGPFunctionLibrary.h"

#include "Components/SkeletalMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(CCGPFunctionLibrary)

UMaterialInstanceDynamic* UCCGPFunctionLibrary::HeadMaterial(USkeletalMeshComponent* Mesh)
{
	if (!Mesh)
	{
		return nullptr;
	}
	const int32 Slot = Mesh->GetMaterialIndex(TEXT("Head"));
	if (Slot == INDEX_NONE)
	{
		return nullptr;
	}
	if (UMaterialInstanceDynamic* MID = Cast<UMaterialInstanceDynamic>(Mesh->GetMaterial(Slot)))
	{
		return MID;
	}
	return Mesh->CreateDynamicMaterialInstance(Slot);
}

void UCCGPFunctionLibrary::SetExpression(USkeletalMeshComponent* Mesh, FName Name, float Value)
{
	if (!Mesh)
	{
		return;
	}
	Mesh->SetMorphTarget(Name, Value);
	if (UMaterialInstanceDynamic* MID = HeadMaterial(Mesh))
	{
		MID->SetScalarParameterValue(Name, Value);
	}
}

void UCCGPFunctionLibrary::SetExpressions(USkeletalMeshComponent* Mesh, const TMap<FName, double>& Expressions)
{
	if (!Mesh || Expressions.IsEmpty())
	{
		return;
	}
	UMaterialInstanceDynamic* MID = HeadMaterial(Mesh);
	for (const TPair<FName, double>& E : Expressions)
	{
		Mesh->SetMorphTarget(E.Key, float(E.Value));
		if (MID)
		{
			MID->SetScalarParameterValue(E.Key, float(E.Value));
		}
	}
}
