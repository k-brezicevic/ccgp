#include "CCGPFunctionLibrary.h"

#include "Animation/MeshDeformerInstance.h"
#include "Components/SkeletalMeshComponent.h"
#include "GroomAsset.h"
#include "GroomBindingAsset.h"
#include "CCGPGroomComponent.h"
#include "GroomComponent.h"
#include "OptimusDeformerInstance.h"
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

void UCCGPFunctionLibrary::SetHair(UGroomComponent* Hair, UCCGPHairSet* HairSet, ECCGPHairStyle HairStyle, float HairLength, ECCGPHairColor HairColor,
	float HairMelanin, float HairRedness, ECCGPLockColor HairLockColor, float HairLocks, float HairTips, float BodySex)
{
	if (!Hair)
	{
		return;
	}
	USkeletalMeshComponent* Parent = Cast<USkeletalMeshComponent>(Hair->GetAttachParent());
	const USkeletalMesh* Mesh = Parent ? Parent->GetSkeletalMeshAsset() : nullptr;
	const FCCGPHairMesh* Entry = HairSet ? HairSet->Meshes.FindByPredicate([Mesh](const FCCGPHairMesh& E) { return E.Mesh == Mesh; }) : nullptr;
	const int32 Style = int32(HairStyle);
	UMeshDeformer* Deformer = Entry ? Entry->Deformer.Get() : nullptr;
	// the female hair from Body Sex 0.5 (without the deformer, which blends them)
	const bool bFemale = Entry && !Deformer && BodySex >= 0.5f && Entry->FemaleGrooms.IsValidIndex(Style) && Entry->FemaleGrooms[Style]
		&& Entry->FemaleBindings.IsValidIndex(Style) && Entry->FemaleBindings[Style];
	UGroomAsset* Groom = !Entry ? nullptr : bFemale ? Entry->FemaleGrooms[Style].Get() : Entry->Grooms.IsValidIndex(Style) ? Entry->Grooms[Style].Get() : nullptr;
	UGroomBindingAsset* Binding = !Entry ? nullptr : bFemale ? Entry->FemaleBindings[Style].Get() : Entry->Bindings.IsValidIndex(Style) ? Entry->Bindings[Style].Get() : nullptr;
	// a female groom made for LOD 0's triangles keeps the mesh at LOD 0 (FCCGPHairMesh::FemaleNeedsLOD0); the mesh
	// goes back to automatic LODs when such a groom comes off. The rendered LOD only: SetForcedLOD (which also forces
	// the streamed LOD) from a construction script leaves the mesh in the editor without its morphs and joints
	auto NeedsLOD0 = [Entry](const UGroomAsset* G)
	{
		const int32 i = G ? Entry->FemaleGrooms.IndexOfByKey(G) : INDEX_NONE;
		return i != INDEX_NONE && Entry->FemaleNeedsLOD0.IsValidIndex(i) && Entry->FemaleNeedsLOD0[i];
	};
	if (Entry && Parent && Groom)
	{
		const bool bWas = NeedsLOD0(Hair->GroomAsset), bNow = NeedsLOD0(Groom);
		ILODSyncInterface* Sync = Parent;
		if (bNow && Sync->GetForceRenderedLOD() != 0)
		{
			Sync->SetForceRenderedLOD(0);
		}
		else if (bWas && !bNow && Sync->GetForceRenderedLOD() == 0)
		{
			Sync->SetForceRenderedLOD(-1);
		}
	}
	if (Groom && Binding && (Hair->GroomAsset != Groom || Hair->BindingAsset != Binding))
	{
		Hair->SetGroomAsset(Groom, Binding);
	}
	// the mesh's deformer if any (CCGPSetup -HairDeformer; after the groom: setting it makes a new deformer instance)
	if (Deformer && Hair->MeshDeformer != Deformer)
	{
		Hair->SetMeshDeformer(Deformer);
	}
	else if (!Deformer && Hair->MeshDeformer)
	{
		Hair->MeshDeformer = nullptr;
		Hair->MeshDeformerInstance = nullptr;
		Hair->MarkRenderStateDirty();
	}
	// Hair Length (the length scale: HairLength / 60) and the deformer's BodySex: a CCGP groom component keeps them
	// and applies them again when UE resets them; a plain one gets them now only
	if (UCCGPGroomComponent* CCGPHair = Cast<UCCGPGroomComponent>(Hair))
	{
		CCGPHair->SetHairValues(HairLength, BodySex);
	}
	else
	{
		Hair->SetHairLengthScaleEnable(true);
		Hair->SetHairLengthScale(FMath::Clamp(HairLength / 60.f, 0.f, 1.f));
		if (UOptimusDeformerInstance* Instance = Cast<UOptimusDeformerInstance>(
			Hair->MeshDeformerInstance ? Hair->MeshDeformerInstance->GetInstanceForSourceDeformer() : nullptr))
		{
			Instance->SetFloatVariable(TEXT("BodySex"), FMath::Clamp(BodySex, 0.f, 1.f));
		}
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
