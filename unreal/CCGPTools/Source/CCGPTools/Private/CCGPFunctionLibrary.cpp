#include "CCGPFunctionLibrary.h"

#include "Components/SkeletalMeshComponent.h"
#include "GroomAsset.h"
#include "GroomBindingAsset.h"
#include "GroomComponent.h"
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

void UCCGPFunctionLibrary::SetHair(UGroomComponent* Hair, UCCGPHairSet* HairSet, ECCGPHairStyle HairStyle, ECCGPHairColor HairColor,
	float HairMelanin, float HairRedness, ECCGPLockColor HairLockColor, float HairLocks, float HairTips)
{
	if (!Hair)
	{
		return;
	}
	const USkeletalMeshComponent* Parent = Cast<USkeletalMeshComponent>(Hair->GetAttachParent());
	const USkeletalMesh* Mesh = Parent ? Parent->GetSkeletalMeshAsset() : nullptr;
	const FCCGPHairMesh* Entry = HairSet ? HairSet->Meshes.FindByPredicate([Mesh](const FCCGPHairMesh& E) { return E.Mesh == Mesh; }) : nullptr;
	const int32 Style = int32(HairStyle);
	if (Entry && Entry->Grooms.IsValidIndex(Style) && Entry->Bindings.IsValidIndex(Style)
		&& (Hair->GroomAsset != Entry->Grooms[Style] || Hair->BindingAsset != Entry->Bindings[Style]))
	{
		Hair->SetGroomAsset(Entry->Grooms[Style], Entry->Bindings[Style]);
	}
	if (Hair->GetNumMaterials() == 0)
	{
		return;
	}
	UMaterialInstanceDynamic* MID = Cast<UMaterialInstanceDynamic>(Hair->GetMaterial(0));
	if (!MID)
	{
		MID = Hair->CreateDynamicMaterialInstance(0);
	}
	if (MID)
	{
		MID->SetScalarParameterValue(TEXT("HairColor"), float(HairColor));
		MID->SetScalarParameterValue(TEXT("Melanin"), HairMelanin);
		MID->SetScalarParameterValue(TEXT("Redness"), HairRedness);
		MID->SetScalarParameterValue(TEXT("LockColor"), float(HairLockColor));
		MID->SetScalarParameterValue(TEXT("Locks"), HairLocks);
		MID->SetScalarParameterValue(TEXT("Tips"), HairTips);
	}
}
