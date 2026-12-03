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
#include "Engine/Texture2D.h"
#include "Factories/MaterialFactoryNew.h"
#include "Factories/MaterialInstanceConstantFactoryNew.h"
#include "MaterialEditingLibrary.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionLinearInterpolate.h"
#include "Materials/MaterialExpressionOneMinus.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "Materials/MaterialExpressionStaticSwitchParameter.h"
#include "Materials/MaterialExpressionTextureSampleParameter2D.h"
#include "Materials/MaterialInstanceConstant.h"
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
	UE_LOG(LogCCGP, Display, TEXT("imported %s -> %s (%d bones, %d morph targets)"), *File, *Mesh->GetPathName(),
		Mesh->GetRefSkeleton().GetNum(), Mesh->GetMorphTargets().Num());
	return Mesh;
}

/** bColour: sRGB colour map; else a linear mask (no sRGB, mask compression) */
UTexture2D* ImportTexture(const FString& File, const FString& Name, bool bColour = true)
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
	Task->bAutomated = true;
	Task->bSave = false;
	FAssetToolsModule::GetModule().Get().ImportAssetTasks({Task});
	UTexture2D* Tex = LoadAsset<UTexture2D>(Name);
	if (!Tex)
	{
		UE_LOG(LogCCGP, Error, TEXT("texture import failed: %s"), *File);
		return nullptr;
	}
	Tex->Modify();
	Tex->SRGB = bColour;
	Tex->CompressionSettings = bColour ? TC_Default : TC_Masks;
	Tex->LODGroup = TEXTUREGROUP_Character;
	Tex->PostEditChange();
	return Tex;
}

template <class T>
T* NewExpression(UMaterial* M, int32 X, int32 Y)
{
	return CastChecked<T>(UMaterialEditingLibrary::CreateMaterialExpression(M, T::StaticClass(), X, Y));
}

UMaterialExpressionScalarParameter* Scalar(UMaterial* M, const TCHAR* Name, float Default, int32 PrimitiveData, int32 Y)
{
	UMaterialExpressionScalarParameter* P = NewExpression<UMaterialExpressionScalarParameter>(M, -900, Y);
	P->ParameterName = Name;
	P->DefaultValue = Default;
	P->Group = TEXT("CCGP");
	P->bUseCustomPrimitiveData = PrimitiveData >= 0;
	P->PrimitiveDataIndex = FMath::Max(PrimitiveData, 0);
	return P;
}

/**
 * M_CCGP_Skin, the same skin model as the Blender materials (scripts/build_materials.py):
 *   colour = lerp(BaseColor_Male, BaseColor_Female, BodySex) x exp(-(Melanin (0.88, 1, 1.18) + Haemoglobin (0, 1, 0.6)))
 * BodySex, Melanin, Haemoglobin come from the component's Custom Primitive Data 0, 1, 2 (per character, no dynamic
 * material instance needed); Roughness is a material parameter. Subsurface Profile shading (the engine's default skin
 * profile). With the static switch HasMask (the Head instances), R of lerp(Mask_Male, Mask_Female, BodySex) marks
 * the eyes: photo colour (no skin tone), EyeRoughness, EyeSpecular (faint: a broad reflection reads as milky; the
 * photo has its own catchlights), no subsurface scattering (Opacity 0; it washed the iris out).
 */
UMaterial* SkinMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale, UTexture2D* DefaultMaskMale,
	UTexture2D* DefaultMaskFemale)
{
	const FString Name = TEXT("M_CCGP_Skin");
	UMaterial* M = LoadAsset<UMaterial>(Name);
	if (!M)
	{
		M = Cast<UMaterial>(FAssetToolsModule::GetModule().Get().CreateAsset(Name, DestPath, UMaterial::StaticClass(), NewObject<UMaterialFactoryNew>()));
	}
	if (!M)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not create %s"), *Name);
		return nullptr;
	}
	M->Modify();
	UMaterialEditingLibrary::DeleteAllMaterialExpressions(M);
	M->SetShadingModel(MSM_SubsurfaceProfile);
	M->SetUsageByFlag(MATUSAGE_SkeletalMesh, true);
	M->SetUsageByFlag(MATUSAGE_MorphTargets, true);

	UMaterialExpressionTextureSampleParameter2D* Tex[4];
	const TCHAR* TexNames[4] = {TEXT("BaseColor_Male"), TEXT("BaseColor_Female"), TEXT("Mask_Male"), TEXT("Mask_Female")};
	UTexture2D* TexDefaults[4] = {DefaultMale, DefaultFemale, DefaultMaskMale, DefaultMaskFemale};
	for (int32 i = 0; i < 4; ++i)
	{
		Tex[i] = NewExpression<UMaterialExpressionTextureSampleParameter2D>(M, -1200, -700 + 300 * i);
		Tex[i]->ParameterName = TexNames[i];
		Tex[i]->Group = TEXT("CCGP");
		Tex[i]->Texture = TexDefaults[i];
		Tex[i]->SamplerType = i < 2 ? SAMPLERTYPE_Color : SAMPLERTYPE_Masks;
	}
	UMaterialExpressionScalarParameter* BodySex = Scalar(M, TEXT("BodySex"), 0.f, 0, 600);
	UMaterialExpressionScalarParameter* Melanin = Scalar(M, TEXT("Melanin"), 0.f, 1, 700);
	UMaterialExpressionScalarParameter* Haemoglobin = Scalar(M, TEXT("Haemoglobin"), 0.f, 2, 800);
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), 0.5f, -1, 950);
	UMaterialExpressionScalarParameter* EyeRoughness = Scalar(M, TEXT("EyeRoughness"), 0.15f, -1, 1050);
	UMaterialExpressionScalarParameter* EyeSpecular = Scalar(M, TEXT("EyeSpecular"), 0.1f, -1, 1150);
	UMaterialExpressionConstant* SkinSpecular = NewExpression<UMaterialExpressionConstant>(M, -850, 400);
	SkinSpecular->R = 0.5f;

	UMaterialExpressionLinearInterpolate* Lerp = NewExpression<UMaterialExpressionLinearInterpolate>(M, -850, -550);
	UMaterialExpressionLinearInterpolate* MaskLerp = NewExpression<UMaterialExpressionLinearInterpolate>(M, -850, 0);
	UMaterialExpressionConstant* Zero = NewExpression<UMaterialExpressionConstant>(M, -850, 200);
	UMaterialExpressionStaticSwitchParameter* HasMask = NewExpression<UMaterialExpressionStaticSwitchParameter>(M, -600, 0);
	HasMask->ParameterName = TEXT("HasMask");
	HasMask->Group = TEXT("CCGP");
	HasMask->DefaultValue = false;
	UMaterialExpressionCustom* Tone = NewExpression<UMaterialExpressionCustom>(M, -550, -400);
	Tone->Description = TEXT("Skin Tone");
	Tone->OutputType = CMOT_Float3;
	Tone->Code = TEXT("return Color * exp(-(Melanin * float3(0.88, 1.0, 1.18) + Haemoglobin * float3(0.0, 1.0, 0.6)));");
	Tone->Inputs.Reset();
	for (const TCHAR* In : {TEXT("Color"), TEXT("Melanin"), TEXT("Haemoglobin")})
	{
		FCustomInput& CI = Tone->Inputs.AddDefaulted_GetRef();
		CI.InputName = In;
	}
	UMaterialExpressionLinearInterpolate* EyeColour = NewExpression<UMaterialExpressionLinearInterpolate>(M, -250, -400);
	UMaterialExpressionLinearInterpolate* EyeRough = NewExpression<UMaterialExpressionLinearInterpolate>(M, -250, 100);
	UMaterialExpressionOneMinus* Scatter = NewExpression<UMaterialExpressionOneMinus>(M, -250, 300);
	UMaterialExpressionLinearInterpolate* EyeSpec = NewExpression<UMaterialExpressionLinearInterpolate>(M, -250, 450);

	auto Link = [](UMaterialExpression* From, const TCHAR* Out, UMaterialExpression* To, const TCHAR* In)
	{
		return UMaterialEditingLibrary::ConnectMaterialExpressions(From, Out, To, In);
	};
	bool bOk = Link(Tex[0], TEXT("RGB"), Lerp, TEXT("A")) && Link(Tex[1], TEXT("RGB"), Lerp, TEXT("B")) &&
		Link(BodySex, TEXT(""), Lerp, TEXT("Alpha")) &&
		Link(Tex[2], TEXT("R"), MaskLerp, TEXT("A")) && Link(Tex[3], TEXT("R"), MaskLerp, TEXT("B")) &&
		Link(BodySex, TEXT(""), MaskLerp, TEXT("Alpha")) &&
		Link(MaskLerp, TEXT(""), HasMask, TEXT("True")) && Link(Zero, TEXT(""), HasMask, TEXT("False")) &&
		Link(Lerp, TEXT(""), Tone, TEXT("Color")) && Link(Melanin, TEXT(""), Tone, TEXT("Melanin")) &&
		Link(Haemoglobin, TEXT(""), Tone, TEXT("Haemoglobin")) &&
		Link(Tone, TEXT(""), EyeColour, TEXT("A")) && Link(Lerp, TEXT(""), EyeColour, TEXT("B")) &&
		Link(HasMask, TEXT(""), EyeColour, TEXT("Alpha")) &&
		Link(Roughness, TEXT(""), EyeRough, TEXT("A")) && Link(EyeRoughness, TEXT(""), EyeRough, TEXT("B")) &&
		Link(HasMask, TEXT(""), EyeRough, TEXT("Alpha")) &&
		Link(HasMask, TEXT(""), Scatter, TEXT("")) &&
		Link(SkinSpecular, TEXT(""), EyeSpec, TEXT("A")) && Link(EyeSpecular, TEXT(""), EyeSpec, TEXT("B")) &&
		Link(HasMask, TEXT(""), EyeSpec, TEXT("Alpha")) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(EyeSpec, TEXT(""), MP_Specular) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(EyeColour, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(EyeRough, TEXT(""), MP_Roughness) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Scatter, TEXT(""), MP_Opacity);
	if (!bOk)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not connect the %s nodes"), *Name);
		return nullptr;
	}
	const TArray<FString> Errors = UMaterialEditingLibrary::RecompileMaterial(M);
	for (const FString& E : Errors)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: %s"), *Name, *E);
	}
	if (Errors.Num())
	{
		return nullptr;
	}
	UE_LOG(LogCCGP, Display, TEXT("built %s"), *M->GetPathName());
	return M;
}

/** MaskMale / MaskFemale null: no material masks (HasMask off) */
UMaterialInstanceConstant* SkinInstance(UMaterial* Parent, const FString& Name, UTexture2D* Male, UTexture2D* Female,
	UTexture2D* MaskMale, UTexture2D* MaskFemale)
{
	UMaterialInstanceConstant* MI = LoadAsset<UMaterialInstanceConstant>(Name);
	if (!MI)
	{
		MI = Cast<UMaterialInstanceConstant>(FAssetToolsModule::GetModule().Get().CreateAsset(Name, DestPath,
			UMaterialInstanceConstant::StaticClass(), NewObject<UMaterialInstanceConstantFactoryNew>()));
	}
	if (!MI)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not create %s"), *Name);
		return nullptr;
	}
	MI->Modify();
	UMaterialEditingLibrary::SetMaterialInstanceParent(MI, Parent);
	UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, TEXT("BaseColor_Male"), Male);
	UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, TEXT("BaseColor_Female"), Female);
	const bool bMask = MaskMale && MaskFemale;
	UMaterialEditingLibrary::SetMaterialInstanceStaticSwitchParameterValue(MI, TEXT("HasMask"), bMask);
	if (bMask)
	{
		UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, TEXT("Mask_Male"), MaskMale);
		UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, TEXT("Mask_Female"), MaskFemale);
	}
	UMaterialEditingLibrary::UpdateMaterialInstance(MI);
	return MI;
}

/** slot "Head..." -> Materials[0], "Body..." -> Materials[1] */
void AssignMaterials(USkeletalMesh* Mesh, UMaterialInterface* Head, UMaterialInterface* Body)
{
	Mesh->Modify();
	for (FSkeletalMaterial& Slot : Mesh->GetMaterials())
	{
		const FString S = Slot.MaterialSlotName.ToString();
		if (S.StartsWith(TEXT("Head")))
		{
			Slot.MaterialInterface = Head;
		}
		else if (S.StartsWith(TEXT("Body")))
		{
			Slot.MaterialInterface = Body;
		}
		else
		{
			UE_LOG(LogCCGP, Warning, TEXT("%s: unknown material slot %s"), *Mesh->GetName(), *S);
		}
	}
	Mesh->PostEditChange();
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
	// (and the classic texture factory for the PNGs: synchronous)
	for (const TCHAR* Flag : {TEXT("Interchange.FeatureFlags.Import.FBX"), TEXT("Interchange.FeatureFlags.Import.PNG")})
	{
		if (IConsoleVariable* CVar = IConsoleManager::Get().FindConsoleVariable(Flag))
		{
			CVar->Set(false, ECVF_SetByCode);
		}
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
	// skin: T_CCGP_<Sex>_<Set>_BaseColor (+ T_CCGP_<Sex>_Head_Mask) -> M_CCGP_Skin -> MI_CCGP_<Set> (male + female
	// maps, blended by BodySex) on SKM_CCGP_Base, MI_CCGP_Female_<Set> (female maps only) on SKM_CCGP_Female
	TArray<UPackage*> Packages;
	TMap<FString, UTexture2D*> Tex;
	for (const TCHAR* Sex : {TEXT("Male"), TEXT("Female")})
	{
		for (const TCHAR* Kind : {TEXT("Head_BaseColor"), TEXT("Body_BaseColor"), TEXT("Head_Mask")})
		{
			const FString File = OutputDir / TEXT("textures") / FString::Printf(TEXT("%s_%s.png"), *FString(Sex).ToLower(), Kind);
			UTexture2D* T = ImportTexture(File, FString::Printf(TEXT("T_CCGP_%s_%s"), Sex, Kind),
				!FString(Kind).EndsWith(TEXT("Mask")));
			if (!T)
			{
				return 1;
			}
			Tex.Add(FString(Sex) + Kind, T);
			Packages.Add(T->GetPackage());
		}
	}
	UMaterial* Skin = SkinMaterial(Tex[TEXT("MaleBody_BaseColor")], Tex[TEXT("FemaleBody_BaseColor")],
		Tex[TEXT("MaleHead_Mask")], Tex[TEXT("FemaleHead_Mask")]);
	if (!Skin)
	{
		return 1;
	}
	Packages.Add(Skin->GetPackage());
	UMaterialInstanceConstant* MI[4];
	int32 k = 0;
	for (const TCHAR* Set : {TEXT("Head"), TEXT("Body")})
	{
		const bool bHead = k == 0;
		UTexture2D* M = Tex[FString(TEXT("Male")) + Set + TEXT("_BaseColor")];
		UTexture2D* F = Tex[FString(TEXT("Female")) + Set + TEXT("_BaseColor")];
		UTexture2D* MM = bHead ? Tex[TEXT("MaleHead_Mask")] : nullptr;
		UTexture2D* FM = bHead ? Tex[TEXT("FemaleHead_Mask")] : nullptr;
		MI[k] = SkinInstance(Skin, FString::Printf(TEXT("MI_CCGP_%s"), Set), M, F, MM, FM);
		MI[k + 2] = SkinInstance(Skin, FString::Printf(TEXT("MI_CCGP_Female_%s"), Set), F, F, FM, FM);
		if (!MI[k] || !MI[k + 2])
		{
			return 1;
		}
		++k;
	}
	for (UMaterialInstanceConstant* I : MI)
	{
		Packages.Add(I->GetPackage());
	}
	AssignMaterials(Base, MI[0], MI[1]);
	AssignMaterials(Female, MI[2], MI[3]);
	UE_LOG(LogCCGP, Display, TEXT("skin: 6 textures, M_CCGP_Skin, MI_CCGP_Head/Body (Base), MI_CCGP_Female_Head/Body (Female)"));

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
	Packages.Append({Base->GetPackage(), Female->GetPackage(), ABP->GetPackage()});
	const bool bSaved = UEditorLoadingAndSavingUtils::SavePackages(Packages, false);
	UE_LOG(LogCCGP, Display, TEXT("%s %d packages"), bSaved ? TEXT("saved") : TEXT("SAVE FAILED"), Packages.Num());
	return bSaved ? 0 : 1;
}
