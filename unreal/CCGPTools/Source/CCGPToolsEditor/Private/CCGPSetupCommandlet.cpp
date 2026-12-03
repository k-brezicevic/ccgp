#include "CCGPSetupCommandlet.h"

#include "AnimGraphNode_CCGPBodySex.h"
#include "AnimGraphNode_LinkedInputPose.h"
#include "AnimGraphNode_Root.h"
#include "Animation/AnimBlueprint.h"
#include "Animation/AnimInstance.h"
#include "Animation/Skeleton.h"
#include "AssetImportTask.h"
#include "AssetToolsModule.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/SkeletalMesh.h"
#include "Factories/AnimBlueprintFactory.h"
#include "Factories/FbxImportUI.h"
#include "Factories/FbxSkeletalMeshImportData.h"
#include "FileHelpers.h"
#include "HAL/IConsoleManager.h"
#include "IAssetTools.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "Materials/MaterialInterface.h"
#include "Misc/Paths.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "SkinnedAssetCompiler.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(CCGPSetupCommandlet)

DEFINE_LOG_CATEGORY_STATIC(LogCCGP, Log, All);

namespace
{
const TCHAR* DestPath = TEXT("/Game/CCGP");
const TCHAR* SkeletonPath = TEXT("/Game/Characters/Mannequins/Meshes/SK_Mannequin.SK_Mannequin");

template <class T>
T* LoadAsset(const FString& Name)
{
	return LoadObject<T>(nullptr, *FString::Printf(TEXT("%s/%s.%s"), DestPath, *Name, *Name), nullptr, LOAD_NoWarn | LOAD_Quiet);
}

USkeletalMesh* ImportMesh(const FString& File, const FString& Name, USkeleton* Skeleton, bool bMorphTargets)
{
	if (!FPaths::FileExists(File))
	{
		UE_LOG(LogCCGP, Error, TEXT("missing %s"), *File);
		return nullptr;
	}
	UAssetImportTask* Task = NewObject<UAssetImportTask>();
	Task->Filename = File;
	Task->DestinationPath = DestPath;
	Task->DestinationName = Name;
	Task->bReplaceExisting = true;
	Task->bReplaceExistingSettings = false;
	Task->bAutomated = true;
	Task->bSave = false;
	UFbxImportUI* UI = NewObject<UFbxImportUI>();
	UI->bAutomatedImportShouldDetectType = false;
	UI->bImportMesh = true;
	UI->bImportAsSkeletal = true;
	UI->MeshTypeToImport = FBXIT_SkeletalMesh;
	UI->OriginalImportType = FBXIT_SkeletalMesh;
	UI->Skeleton = Skeleton;
	UI->bImportAnimations = false;
	UI->bImportMaterials = false;
	UI->bImportTextures = false;
	UI->bCreatePhysicsAsset = false;
	UI->SkeletalMeshImportData->bImportMorphTargets = bMorphTargets;
	UI->SkeletalMeshImportData->bUpdateSkeletonReferencePose = false;
	Task->Options = UI;
	// an existing asset is reimported with the import settings stored on it, not the task's: set them there too
	if (USkeletalMesh* Existing = LoadAsset<USkeletalMesh>(Name))
	{
		UFbxSkeletalMeshImportData* Data = Cast<UFbxSkeletalMeshImportData>(Existing->GetAssetImportData());
		if (!Data)
		{
			Data = NewObject<UFbxSkeletalMeshImportData>(Existing, NAME_None, RF_NoFlags, UI->SkeletalMeshImportData);
			Data->AddFileName(File, 0);
			Existing->SetAssetImportData(Data);
		}
		Data->bImportMorphTargets = bMorphTargets;
		Data->bUpdateSkeletonReferencePose = false;
	}
	FAssetToolsModule::GetModule().Get().ImportAssetTasks({Task});
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();     // the mesh (and its morph targets) builds async
	USkeletalMesh* Mesh = LoadAsset<USkeletalMesh>(Name);
	if (!Mesh)
	{
		UE_LOG(LogCCGP, Error, TEXT("import failed: %s"), *File);
		return nullptr;
	}
	Mesh->Modify();
	for (FSkeletalMaterial& Slot : Mesh->GetMaterials())
	{
		if (UMaterialInterface* Material = LoadAsset<UMaterialInterface>(Slot.MaterialSlotName.ToString()))
		{
			Slot.MaterialInterface = Material;
		}
	}
	UE_LOG(LogCCGP, Display, TEXT("imported %s -> %s (%d bones, %d morph targets)"), *File, *Mesh->GetPathName(),
		Mesh->GetRefSkeleton().GetNum(), Mesh->GetMorphTargets().Num());
	return Mesh;
}

TArray<FTransform> ComponentSpace(const FReferenceSkeleton& Ref)
{
	const TArray<FTransform>& Local = Ref.GetRefBonePose();
	TArray<FTransform> Out;
	Out.SetNum(Local.Num());
	for (int32 i = 0; i < Local.Num(); ++i)
	{
		const int32 Parent = Ref.GetParentIndex(i);
		Out[i] = Parent == INDEX_NONE ? Local[i] : Local[i] * Out[Parent];
	}
	return Out;
}

/** female joint - male joint, as the local (parent-space) translation of the male skeleton */
TArray<FCCGPBoneOffset> JointOffsets(const USkeletalMesh* Base, const USkeletalMesh* Female)
{
	const FReferenceSkeleton& RB = Base->GetRefSkeleton();
	const FReferenceSkeleton& RF = Female->GetRefSkeleton();
	const TArray<FTransform> CB = ComponentSpace(RB);
	const TArray<FTransform> CF = ComponentSpace(RF);
	TArray<FVector> World;
	World.SetNum(RB.GetNum());
	for (int32 i = 0; i < RB.GetNum(); ++i)
	{
		const int32 j = RF.FindBoneIndex(RB.GetBoneName(i));
		World[i] = j == INDEX_NONE ? FVector::ZeroVector : CF[j].GetLocation() - CB[i].GetLocation();
	}
	TArray<FCCGPBoneOffset> Out;
	float MaxMove = 0.f;
	FName MaxBone;
	for (int32 i = 0; i < RB.GetNum(); ++i)
	{
		const int32 Parent = RB.GetParentIndex(i);
		const FVector D = World[i] - (Parent == INDEX_NONE ? FVector::ZeroVector : World[Parent]);
		const FVector L = Parent == INDEX_NONE ? D : CB[Parent].GetRotation().UnrotateVector(D);
		if (World[i].Size() > MaxMove)
		{
			MaxMove = World[i].Size();
			MaxBone = RB.GetBoneName(i);
		}
		if (L.Size() > 1e-3)
		{
			Out.Add({RB.GetBoneName(i), L});
		}
	}
	UE_LOG(LogCCGP, Display, TEXT("joint offsets: %d bones, largest move %s %.1f cm"), Out.Num(), *MaxBone.ToString(), MaxMove);
	return Out;
}

UEdGraphPin* FirstOutput(UEdGraphNode* Node)
{
	for (UEdGraphPin* Pin : Node->Pins)
	{
		if (Pin->Direction == EGPD_Output)
		{
			return Pin;
		}
	}
	return nullptr;
}

UAnimBlueprint* PostProcessBlueprint(USkeleton* Skeleton, USkeletalMesh* Preview, const TArray<FCCGPBoneOffset>& Offsets)
{
	const FString Name = TEXT("ABP_CCGP_PostProcess");
	UAnimBlueprint* ABP = LoadAsset<UAnimBlueprint>(Name);
	if (!ABP)
	{
		UAnimBlueprintFactory* Factory = NewObject<UAnimBlueprintFactory>();
		Factory->TargetSkeleton = Skeleton;
		Factory->PreviewSkeletalMesh = Preview;
		Factory->ParentClass = UAnimInstance::StaticClass();
		Factory->BlueprintType = BPTYPE_Normal;
		Factory->bTemplate = false;
		ABP = Cast<UAnimBlueprint>(FAssetToolsModule::GetModule().Get().CreateAsset(Name, DestPath, UAnimBlueprint::StaticClass(), Factory));
	}
	if (!ABP)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not create %s"), *Name);
		return nullptr;
	}
	ABP->Modify();
	UEdGraph* Graph = nullptr;
	for (UEdGraph* G : ABP->FunctionGraphs)
	{
		if (G->GetFName() == UEdGraphSchema_K2::GN_AnimGraph)
		{
			Graph = G;
		}
	}
	UAnimGraphNode_Root* Root = nullptr;
	if (Graph)
	{
		for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
		{
			if (UAnimGraphNode_Root* R = Cast<UAnimGraphNode_Root>(Node))
			{
				Root = R;
			}
			else
			{
				Graph->RemoveNode(Node);
			}
		}
	}
	if (!Root)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s has no AnimGraph output node"), *Name);
		return nullptr;
	}
	FGraphNodeCreator<UAnimGraphNode_LinkedInputPose> InputCreator(*Graph);
	UAnimGraphNode_LinkedInputPose* Input = InputCreator.CreateNode();
	Input->NodePosX = Root->NodePosX - 700;
	Input->NodePosY = Root->NodePosY;
	InputCreator.Finalize();
	FGraphNodeCreator<UAnimGraphNode_CCGPBodySex> BodySexCreator(*Graph);
	UAnimGraphNode_CCGPBodySex* BodySex = BodySexCreator.CreateNode();
	BodySex->Node.Offsets = Offsets;
	BodySex->NodePosX = Root->NodePosX - 350;
	BodySex->NodePosY = Root->NodePosY;
	BodySexCreator.Finalize();
	const UEdGraphSchema* Schema = Graph->GetSchema();
	const bool bLinked = Schema->TryCreateConnection(FirstOutput(Input), BodySex->FindPin(TEXT("Source"))) &&
		Schema->TryCreateConnection(FirstOutput(BodySex), Root->FindPin(TEXT("Result")));
	if (!bLinked)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not link the AnimGraph nodes"));
		return nullptr;
	}
	FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(ABP);
	FKismetEditorUtilities::CompileBlueprint(ABP);
	if (ABP->Status == BS_Error || !ABP->GeneratedClass)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s failed to compile"), *Name);
		return nullptr;
	}
	UE_LOG(LogCCGP, Display, TEXT("built %s: Input Pose -> CCGP Body Sex -> Output Pose"), *ABP->GetPathName());
	return ABP;
}
}

UCCGPSetupCommandlet::UCCGPSetupCommandlet()
{
	IsClient = false;
	IsServer = false;
	IsEditor = true;
	LogToConsole = true;
}

int32 UCCGPSetupCommandlet::Main(const FString& Params)
{
	FString OutputDir = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / TEXT("../../output"));
	FParse::Value(*Params, TEXT("Output="), OutputDir);
	// the classic FBX importer (its options are set below); Interchange would take its own pipeline settings
	if (IConsoleVariable* CVar = IConsoleManager::Get().FindConsoleVariable(TEXT("Interchange.FeatureFlags.Import.FBX")))
	{
		CVar->Set(false, ECVF_SetByCode);
	}
	USkeleton* Skeleton = LoadObject<USkeleton>(nullptr, SkeletonPath);
	if (!Skeleton)
	{
		UE_LOG(LogCCGP, Error, TEXT("missing %s"), SkeletonPath);
		return 1;
	}
	USkeletalMesh* Base = ImportMesh(OutputDir / TEXT("base_shared.fbx"), TEXT("SKM_CCGP_Base"), Skeleton, true);
	USkeletalMesh* Female = ImportMesh(OutputDir / TEXT("female_base.fbx"), TEXT("SKM_CCGP_Female"), Skeleton, false);
	if (!Base || !Female)
	{
		return 1;
	}
	UAnimBlueprint* ABP = PostProcessBlueprint(Skeleton, Base, JointOffsets(Base, Female));
	if (!ABP)
	{
		return 1;
	}
	Base->Modify();
	Base->SetPostProcessAnimBlueprint(ABP->GeneratedClass.Get());
	if (!Female->GetPhysicsAsset() && Base->GetPhysicsAsset())
	{
		Female->SetPhysicsAsset(Base->GetPhysicsAsset());
	}
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();
	const bool bSaved = UEditorLoadingAndSavingUtils::SavePackages({Base->GetPackage(), Female->GetPackage(), ABP->GetPackage()}, false);
	UE_LOG(LogCCGP, Display, TEXT("%s"), bSaved ? TEXT("saved SKM_CCGP_Base, SKM_CCGP_Female, ABP_CCGP_PostProcess") : TEXT("SAVE FAILED"));
	return bSaved ? 0 : 1;
}
