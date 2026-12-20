#include "CCGPSetupCommandlet.h"

#include "AnimGraphNode_CCGPBodySex.h"
#include "AnimGraphNode_CCGPFaceGuard.h"
#include "Algo/BinarySearch.h"
#include "CCGPFunctionLibrary.h"
#include "Animation/AnimCurveMetadata.h"
#include "Animation/AnimData/IAnimationDataController.h"
#include "Animation/AnimSequence.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Animation/SkeletalMeshActor.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "UObject/Package.h"
#include "AnimGraphNode_LinkedInputPose.h"
#include "AnimGraphNode_Root.h"
#include "Animation/AnimBlueprint.h"
#include "Animation/AnimInstance.h"
#include "Animation/MorphTarget.h"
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
#include "Interfaces/ITargetPlatformManagerModule.h"
#include "LODUtilities.h"
#include "Misc/FileHelper.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "Engine/Texture2D.h"
#include "Factories/MaterialFactoryNew.h"
#include "Factories/MaterialInstanceConstantFactoryNew.h"
#include "MaterialEditingLibrary.h"
#include "Materials/Material.h"
#include "MaterialShared.h"
#include "RHIShaderPlatform.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionLinearInterpolate.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "Materials/MaterialExpressionStaticSwitchParameter.h"
#include "Materials/MaterialExpressionTextureCoordinate.h"
#include "Materials/MaterialExpressionTextureSampleParameter2D.h"
#include "Materials/MaterialInstanceConstant.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Misc/Paths.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "PhysicsAssetUtils.h"
#include "MeshUtilitiesCommon.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
#include "SkinnedAssetCompiler.h"
#include "AssetCompilingManager.h"
#include "GeometryCollection/ManagedArrayCollection.h"
#include "OptimusBindingTypes.h"
#include "OptimusDataTypeRegistry.h"
#include "OptimusDeformer.h"
#include "OptimusDiagnostic.h"
#include "OptimusNode.h"
#include "OptimusNodeGraph.h"
#include "OptimusNodePin.h"
#include "OptimusShaderText.h"
#include "OptimusVariableDescription.h"
#include "ShaderCompiler.h"
#include "GroomAsset.h"
#include "GroomAssetRendering.h"
#include "GroomBindingAsset.h"
#include "GroomBindingCompiler.h"
#include "GroomImportOptions.h"
#include "HairAttributes.h"
#include "HairDescription.h"
#include "HairStrandsCore.h"
#include "Materials/MaterialExpressionHairAttributes.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(CCGPSetupCommandlet)

DEFINE_LOG_CATEGORY_STATIC(LogCCGP, Log, All);

namespace
{
const TCHAR* DestPath = TEXT("/Game/CCGP");
const TCHAR* HairPath = TEXT("/Game/CCGP/Hair");
/** -HairDeformer: build the hair deformers and put them in DA_CCGP_Hair (experimental, see SetupGrooms) */
bool GHairDeformer = false;
const TCHAR* SkeletonPath = TEXT("/Game/Characters/Mannequins/Meshes/SK_Mannequin.SK_Mannequin");

template <class T>
T* LoadAsset(const FString& Name)
{
	return LoadObject<T>(nullptr, *FString::Printf(TEXT("%s/%s.%s"), DestPath, *Name, *Name), nullptr, LOAD_NoWarn | LOAD_Quiet);
}

/**
 * SKM_CCGP_Base_PhysicsAsset (created, or emptied for a rebuild): a capsule on each of the Mannequin's 22 body bones
 * (PA_Mannequin's set: pelvis, spine, neck, head, clavicles, arms, hands, legs, feet), each fitted to the vertices of
 * that bone and of its children without a body of their own (fingers -> hand, twist bones -> limb, ball -> foot),
 * jointed to the nearest parent body (limited, collision off between them). The skeletal mesh component's bounds are
 * the union of these bodies: an earlier auto-generated asset (UE's default 20 cm minimum bone size) had only pelvis,
 * spine_04 and the upper arms, so the head, hands and feet lay outside the bounds and were culled in close-ups.
 * (FPhysicsAssetUtils::CreateFromSkeletalMesh can't run here: its overlap pass needs a scene that renders skinned
 * meshes, which a commandlet's preview scene doesn't.) Shared by SKM_CCGP_Female (the bones follow Body_Sex).
 */
UPhysicsAsset* BodyPhysicsAsset(USkeletalMesh* Base)
{
	static const TCHAR* BodyBones[] = {TEXT("pelvis"), TEXT("spine_02"), TEXT("spine_03"), TEXT("spine_04"),
		TEXT("spine_05"), TEXT("neck_01"), TEXT("neck_02"), TEXT("head"), TEXT("clavicle_l"), TEXT("upperarm_l"),
		TEXT("lowerarm_l"), TEXT("hand_l"), TEXT("clavicle_r"), TEXT("upperarm_r"), TEXT("lowerarm_r"), TEXT("hand_r"),
		TEXT("thigh_l"), TEXT("calf_l"), TEXT("foot_l"), TEXT("thigh_r"), TEXT("calf_r"), TEXT("foot_r")};
	const FString Name = TEXT("SKM_CCGP_Base_PhysicsAsset");
	UPhysicsAsset* PA = LoadAsset<UPhysicsAsset>(Name);
	if (!PA)
	{
		PA = NewObject<UPhysicsAsset>(CreatePackage(*(FString(DestPath) / Name)), *Name, RF_Public | RF_Standalone);
		FAssetRegistryModule::AssetCreated(PA);
	}
	PA->Modify();
	PA->SkeletalBodySetups.Empty();
	PA->ConstraintSetup.Empty();
	PA->CollisionDisableTable.Empty();
	PA->UpdateBodySetupIndexMap();                     // (FindBodyIndex would still find the old bodies)
	PA->UpdateBoundsBodiesArray();
	PA->PreviewSkeletalMesh = Base;
	const FReferenceSkeleton& Ref = Base->GetRefSkeleton();
	TArray<int32> Physical;                            // bone indices, parents first (the skeleton's order)
	for (const TCHAR* B : BodyBones)
	{
		const int32 I = Ref.FindBoneIndex(B);
		if (I == INDEX_NONE)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: no bone %s"), *Name, B);
			return nullptr;
		}
		Physical.Add(I);
	}
	Physical.Sort();
	FPhysAssetCreateParams Params;                     // capsules, oriented along their vertices, child bones included
	Params.GeomType = EFG_Sphyl;
	Params.bDisableCollisionsByDefault = true;
	TArray<FString> Made;
	for (const int32 I : Physical)
	{
		const FName Bone = Ref.GetBoneName(I);
		const int32 Body = FPhysicsAssetUtils::CreateNewBody(PA, Bone, Params);
		if (!FPhysicsAssetUtils::CreateCollisionFromBone(PA->SkeletalBodySetups[Body], Base, I, Params, FBoneVertInfo(), PA, Physical))
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: no collision for %s"), *Name, *Bone.ToString());
			return nullptr;
		}
		int32 P = I, ParentBody = INDEX_NONE;
		FName ParentBone;
		while (ParentBody == INDEX_NONE && (P = Ref.GetParentIndex(P)) != INDEX_NONE)
		{
			ParentBone = Ref.GetBoneName(P);
			ParentBody = PA->FindBodyIndex(ParentBone);
		}
		if (ParentBody != INDEX_NONE && FPhysicsAssetUtils::CanCreateConstraints())
		{
			UPhysicsConstraintTemplate* CS = PA->ConstraintSetup[FPhysicsAssetUtils::CreateNewConstraint(PA, Bone)];
			CS->DefaultInstance.SetAngularSwing1Motion(Params.AngularConstraintMode);
			CS->DefaultInstance.SetAngularSwing2Motion(Params.AngularConstraintMode);
			CS->DefaultInstance.SetAngularTwistMotion(Params.AngularConstraintMode);
			CS->DefaultInstance.ConstraintBone1 = Bone;
			CS->DefaultInstance.ConstraintBone2 = ParentBone;
			CS->DefaultInstance.SnapTransformsToDefault(EConstraintTransformComponentFlags::All, PA);
			CS->SetDefaultProfile(CS->DefaultInstance);
			PA->DisableCollision(Body, ParentBody);
		}
		const FBox Box = PA->SkeletalBodySetups[Body]->AggGeom.CalcAABB(FTransform::Identity);
		Made.Add(FString::Printf(TEXT("%s %.0f"), *Bone.ToString(), Box.GetSize().GetMax()));
	}
	PA->UpdateBodySetupIndexMap();
	PA->UpdateBoundsBodiesArray();
	PA->PostEditChange();
	Base->SetPhysicsAsset(PA);
	UE_LOG(LogCCGP, Display, TEXT("built %s: %d bodies, %d joints (bone, capsule size cm: %s)"), *PA->GetPathName(),
		PA->SkeletalBodySetups.Num(), PA->ConstraintSetup.Num(), *FString::Join(Made, TEXT(", ")));
	return PA;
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

enum class ETexKind
{
	Color,     // sRGB
	Normal,    // tangent-space normal, OpenGL convention from Blender (+Y up): green flipped for UE
	Mask       // linear data, four channels
};

UTexture2D* ImportTexture(const FString& File, const FString& Name, ETexKind Kind = ETexKind::Color)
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
	Tex->SRGB = Kind == ETexKind::Color;
	Tex->LODGroup = Kind == ETexKind::Normal ? TEXTUREGROUP_CharacterNormalMap : TEXTUREGROUP_Character;
	Tex->CompressionSettings = Kind == ETexKind::Normal ? TC_Normalmap : Kind == ETexKind::Mask ? TC_Masks : TC_Default;
	Tex->bFlipGreenChannel = Kind == ETexKind::Normal;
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

/** a material asset under DestPath (created, or emptied for a rebuild), skeletal mesh + morph target usage */
UMaterial* NewMaterial(const FString& Name, EMaterialShadingModel Shading)
{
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
	M->SetShadingModel(Shading);
	M->SetUsageByFlag(MATUSAGE_SkeletalMesh, true);
	M->SetUsageByFlag(MATUSAGE_MorphTargets, true);
	return M;
}

/** <Prefix>_Male / <Prefix>_Female colour texture parameters, lerped by BodySex (Custom Primitive Data 0); Alpha:
 * also their alpha, lerped. UVs: per sex an expression to sample its texture at (default the mesh UVs) */
UMaterialExpressionLinearInterpolate* SexBlend(UMaterial* M, const TCHAR* Prefix, UTexture2D* DefaultMale,
	UTexture2D* DefaultFemale, bool& bOk, UMaterialExpressionLinearInterpolate** Alpha = nullptr,
	UMaterialExpression* const* UVs = nullptr)
{
	UMaterialExpressionTextureSampleParameter2D* Tex[2];
	UTexture2D* TexDefaults[2] = {DefaultMale, DefaultFemale};
	bool bUVs = true;
	for (int32 i = 0; i < 2; ++i)
	{
		Tex[i] = NewExpression<UMaterialExpressionTextureSampleParameter2D>(M, -1200, -400 + 300 * i);
		Tex[i]->ParameterName = FName(FString::Printf(TEXT("%s_%s"), Prefix, i ? TEXT("Female") : TEXT("Male")));
		Tex[i]->Group = TEXT("CCGP");
		Tex[i]->Texture = TexDefaults[i];
		Tex[i]->SamplerType = SAMPLERTYPE_Color;
		if (UVs && UVs[i])
		{
			bUVs = bUVs && UMaterialEditingLibrary::ConnectMaterialExpressions(UVs[i], TEXT(""), Tex[i], TEXT("UVs"));
		}
	}
	UMaterialExpressionScalarParameter* BodySex = Scalar(M, TEXT("BodySex"), 0.f, 0, 200);
	UMaterialExpressionLinearInterpolate* Lerp = NewExpression<UMaterialExpressionLinearInterpolate>(M, -850, -250);
	bOk = bUVs && UMaterialEditingLibrary::ConnectMaterialExpressions(Tex[0], TEXT("RGB"), Lerp, TEXT("A")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(Tex[1], TEXT("RGB"), Lerp, TEXT("B")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(BodySex, TEXT(""), Lerp, TEXT("Alpha"));
	if (Alpha)
	{
		*Alpha = NewExpression<UMaterialExpressionLinearInterpolate>(M, -850, 0);
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Tex[0], TEXT("A"), *Alpha, TEXT("A")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(Tex[1], TEXT("A"), *Alpha, TEXT("B")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(BodySex, TEXT(""), *Alpha, TEXT("Alpha"));
	}
	return Lerp;
}

UMaterial* Finish(UMaterial* M, bool bOk)
{
	if (!bOk)
	{
		UE_LOG(LogCCGP, Error, TEXT("could not connect the %s nodes"), *M->GetName());
		return nullptr;
	}
	const TArray<FString> Errors = UMaterialEditingLibrary::RecompileMaterial(M);
	for (const FString& E : Errors)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: %s"), *M->GetName(), *E);
	}
	if (Errors.Num())
	{
		return nullptr;
	}
	UE_LOG(LogCCGP, Display, TEXT("built %s"), *M->GetPathName());
	return M;
}

/** compiles the instance's shaders for this platform now and returns its permutation's compile errors; only with
 *  -AllowCommandletRendering (a commandlet compiles no shaders without it; the -FaceTest preview needs it off) */
TArray<FString> ShaderErrors(UMaterialInstance* MI)
{
	TArray<FString> Errors;
	if (!FApp::CanEverRender())
	{
		UE_LOG(LogCCGP, Display, TEXT("%s: shaders not checked (run with -AllowCommandletRendering to)"), *MI->GetName());
		return Errors;
	}
	MI->ForceRecompileForRendering(EMaterialShaderPrecompileMode::Synchronous);
	if (FMaterialResource* R = MI->GetMaterialResource(GShaderPlatformForFeatureLevel[GMaxRHIFeatureLevel]))
	{
		R->FinishCompilation();
		Errors = R->GetCompileErrors();
	}
	return Errors;
}

/** output/textures/wrinkles.json (scripts/build_wrinkles.py): per map a normal texture, a mask texture and per mask
 *  channel the curves (ARKit names) that weight it, weight = saturate(sum factor x curve) */
struct FWrinkleMap
{
	FString Key;
	UTexture2D* Normal = nullptr;
	UTexture2D* Mask = nullptr;
	TArray<TPair<FName, float>> Channels[4];
};

bool LoadWrinkles(const FString& Dir, TArray<FWrinkleMap>& Out, TArray<UPackage*>& Packages)
{
	FString Text;
	TSharedPtr<FJsonObject> Root;
	const FString File = Dir / TEXT("wrinkles.json");
	if (!FFileHelper::LoadFileToString(Text, *File))
	{
		UE_LOG(LogCCGP, Warning, TEXT("no %s: no wrinkle maps"), *File);
		return true;
	}
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		UE_LOG(LogCCGP, Error, TEXT("could not read %s"), *File);
		return false;
	}
	for (const TPair<FString, TSharedPtr<FJsonValue>>& M : Root->GetObjectField(TEXT("maps"))->Values)
	{
		const TSharedPtr<FJsonObject>& O = M.Value->AsObject();
		FWrinkleMap& W = Out.AddDefaulted_GetRef();
		W.Key = M.Key;
		W.Normal = ImportTexture(Dir / O->GetStringField(TEXT("normal")), FString::Printf(TEXT("T_CCGP_Wrinkle_%s_Normal"), *M.Key), ETexKind::Normal);
		W.Mask = ImportTexture(Dir / O->GetStringField(TEXT("mask")), FString::Printf(TEXT("T_CCGP_Wrinkle_%s_Mask"), *M.Key), ETexKind::Mask);
		if (!W.Normal || !W.Mask)
		{
			return false;
		}
		Packages.Append({W.Normal->GetPackage(), W.Mask->GetPackage()});
		const TCHAR* Names[4] = {TEXT("R"), TEXT("G"), TEXT("B"), TEXT("A")};
		const TSharedPtr<FJsonObject>& Ch = O->GetObjectField(TEXT("channels"));
		for (int32 c = 0; c < 4; ++c)
		{
			const TSharedPtr<FJsonObject>* C = nullptr;
			if (Ch->TryGetObjectField(Names[c], C))
			{
				for (const TPair<FString, TSharedPtr<FJsonValue>>& V : (*C)->Values)
				{
					W.Channels[c].Emplace(FName(*V.Key), float(V.Value->AsNumber()));
				}
			}
		}
	}
	return true;
}

TArray<FName> WrinkleCurves(const TArray<FWrinkleMap>& Maps)
{
	TArray<FName> Curves;
	for (const FWrinkleMap& W : Maps)
	{
		for (const TArray<TPair<FName, float>>& C : W.Channels)
		{
			for (const TPair<FName, float>& V : C)
			{
				Curves.AddUnique(V.Key);
			}
		}
	}
	return Curves;
}

/** the "Wrinkles" static switch (on for the Head instances): off -> flat (0, 0, 1); on -> a Custom node summing the
 *  wrinkle normals' slopes, each map's weighted by saturate(dot(mask, channel weights)), the channel weights from
 *  scalar parameters named after the curves (set by animation curves flagged Material) */
UMaterialExpressionStaticSwitchParameter* WrinkleNormal(UMaterial* M, const TArray<FWrinkleMap>& Maps, bool& bOk)
{
	UMaterialExpressionStaticSwitchParameter* Switch = NewExpression<UMaterialExpressionStaticSwitchParameter>(M, -300, 600);
	Switch->ParameterName = TEXT("Wrinkles");
	Switch->Group = TEXT("CCGP");
	Switch->DefaultValue = false;
	UMaterialExpressionConstant3Vector* Flat = NewExpression<UMaterialExpressionConstant3Vector>(M, -550, 800);
	Flat->Constant = FLinearColor(0.f, 0.f, 1.f);
	UMaterialExpressionCustom* Sum = NewExpression<UMaterialExpressionCustom>(M, -550, 600);
	Sum->Description = TEXT("Wrinkle Normal");
	Sum->OutputType = CMOT_Float3;
	Sum->Inputs.Reset();
	const TArray<FName> Curves = WrinkleCurves(Maps);
	FString Code = TEXT("float2 s = 0;\n");
	for (const FWrinkleMap& W : Maps)
	{
		TArray<FString> Ws;
		for (const TArray<TPair<FName, float>>& C : W.Channels)
		{
			TArray<FString> Terms;
			for (const TPair<FName, float>& V : C)
			{
				Terms.Add(FString::Printf(TEXT("%g * %s"), V.Value, *V.Key.ToString()));
			}
			Ws.Add(Terms.Num() ? FString::Printf(TEXT("saturate(%s)"), *FString::Join(Terms, TEXT(" + "))) : TEXT("0"));
		}
		Code += FString::Printf(TEXT("s += N%s.xy * saturate(dot(M%s, float4(%s)));\n"), *W.Key, *W.Key, *FString::Join(Ws, TEXT(", ")));
	}
	Code += TEXT("return normalize(float3(s, 1));");
	Sum->Code = Code;
	int32 Y = 600;
	for (const FWrinkleMap& W : Maps)
	{
		UMaterialExpressionTextureSampleParameter2D* N = NewExpression<UMaterialExpressionTextureSampleParameter2D>(M, -900, Y);
		N->ParameterName = FName(FString::Printf(TEXT("Wrinkle_%s_Normal"), *W.Key));
		N->Group = TEXT("CCGP Wrinkles");
		N->Texture = W.Normal;
		N->SamplerType = SAMPLERTYPE_Normal;
		UMaterialExpressionTextureSampleParameter2D* K = NewExpression<UMaterialExpressionTextureSampleParameter2D>(M, -900, Y + 250);
		K->ParameterName = FName(FString::Printf(TEXT("Wrinkle_%s_Mask"), *W.Key));
		K->Group = TEXT("CCGP Wrinkles");
		K->Texture = W.Mask;
		K->SamplerType = SAMPLERTYPE_Masks;
		Y += 500;
		Sum->Inputs.AddDefaulted_GetRef().InputName = FName(TEXT("N") + W.Key);
		Sum->Inputs.AddDefaulted_GetRef().InputName = FName(TEXT("M") + W.Key);
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(N, TEXT("RGB"), Sum, *(TEXT("N") + W.Key)) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(K, TEXT("RGBA"), Sum, *(TEXT("M") + W.Key));
	}
	for (const FName C : Curves)
	{
		UMaterialExpressionScalarParameter* P = NewExpression<UMaterialExpressionScalarParameter>(M, -1200, Y);
		P->ParameterName = C;
		P->DefaultValue = 0.f;
		P->Group = TEXT("CCGP Wrinkles");
		Y += 100;
		Sum->Inputs.AddDefaulted_GetRef().InputName = C;
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(P, TEXT(""), Sum, C.ToString());
	}
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Sum, TEXT(""), Switch, TEXT("True")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(Flat, TEXT(""), Switch, TEXT("False"));
	return Switch;
}

/**
 * M_CCGP_Skin, the same skin model as the Blender materials (scripts/build_materials.py):
 *   colour = lerp(BaseColor_Male, BaseColor_Female, BodySex) x exp(-(Melanin (0.88, 1, 1.18) + Haemoglobin (0, 1, 0.6)))
 * BodySex, Melanin, Haemoglobin come from the component's Custom Primitive Data 0, 1, 2 (per character, no dynamic
 * material instance needed); Roughness is a material parameter. Subsurface Profile shading (the engine's default skin
 * profile). Normal: the expression wrinkle maps behind the "Wrinkles" static switch (WrinkleNormal), when there are any.
 */
UMaterial* SkinMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale, const TArray<FWrinkleMap>& Wrinkles)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_Skin"), MSM_SubsurfaceProfile);
	if (!M)
	{
		return nullptr;
	}
	bool bOk = false;
	UMaterialExpressionLinearInterpolate* Lerp = SexBlend(M, TEXT("BaseColor"), DefaultMale, DefaultFemale, bOk);
	UMaterialExpressionScalarParameter* Melanin = Scalar(M, TEXT("Melanin"), 0.f, 1, 300);
	UMaterialExpressionScalarParameter* Haemoglobin = Scalar(M, TEXT("Haemoglobin"), 0.f, 2, 400);
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), 0.5f, -1, 550);
	UMaterialExpressionCustom* Tone = NewExpression<UMaterialExpressionCustom>(M, -550, -100);
	Tone->Description = TEXT("Skin Tone");
	Tone->OutputType = CMOT_Float3;
	Tone->Code = TEXT("return Color * exp(-(Melanin * float3(0.88, 1.0, 1.18) + Haemoglobin * float3(0.0, 1.0, 0.6)));");
	Tone->Inputs.Reset();
	for (const TCHAR* In : {TEXT("Color"), TEXT("Melanin"), TEXT("Haemoglobin")})
	{
		FCustomInput& CI = Tone->Inputs.AddDefaulted_GetRef();
		CI.InputName = In;
	}
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Lerp, TEXT(""), Tone, TEXT("Color")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(Melanin, TEXT(""), Tone, TEXT("Melanin")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(Haemoglobin, TEXT(""), Tone, TEXT("Haemoglobin")) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Tone, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness);
	if (Wrinkles.Num())
	{
		UMaterialExpression* Switch = WrinkleNormal(M, Wrinkles, bOk);
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Switch, TEXT(""), MP_Normal);
	}
	return Finish(M, bOk);
}

/**
 * output/textures/eye_uv.json (scripts/build_textures.py): per sex the UV radii of the eye map's pupil and iris
 * edges -> per sex a Custom expression giving the UVs to sample its map at, so that both maps' pupil and iris edges
 * sit at the BodySex blend of the radii (one iris edge at in-between values, not two): the radius from the centre
 * remapped piecewise linearly (0 .. pupil .. iris .. 0.5 of the blend onto the map's own), the direction kept; as
 * the Blender material (build_materials.eye_uvs). Without the file: nullptrs (the mesh UVs).
 */
void EyeUVs(UMaterial* M, const FString& Dir, UMaterialExpression* Out[2], bool& bOk)
{
	Out[0] = Out[1] = nullptr;
	FString Text;
	TSharedPtr<FJsonObject> Root;
	const FString File = Dir / TEXT("eye_uv.json");
	if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root)
		|| !Root.IsValid())
	{
		UE_LOG(LogCCGP, Warning, TEXT("no %s: the eye maps blend unaligned"), *File);
		return;
	}
	double P[2], I[2];
	const TCHAR* Sexes[2] = {TEXT("male"), TEXT("female")};
	for (int32 i = 0; i < 2; ++i)
	{
		const TSharedPtr<FJsonObject>& S = Root->GetObjectField(Sexes[i]);
		P[i] = S->GetNumberField(TEXT("pupil"));
		I[i] = S->GetNumberField(TEXT("iris"));
	}
	UMaterialExpressionTextureCoordinate* UV = NewExpression<UMaterialExpressionTextureCoordinate>(M, -1800, -250);
	UMaterialExpressionScalarParameter* BodySex = Scalar(M, TEXT("BodySex"), 0.f, 0, -100);
	for (int32 i = 0; i < 2; ++i)
	{
		UMaterialExpressionCustom* C = NewExpression<UMaterialExpressionCustom>(M, -1500, -400 + 300 * i);
		C->Description = FString::Printf(TEXT("Eye UV %s"), Sexes[i]);
		C->OutputType = CMOT_Float2;
		C->Code = FString::Printf(TEXT(
			"float2 d = UV - 0.5;\n"
			"float r = length(d);\n"
			"float p = lerp(%.9g, %.9g, S), i = lerp(%.9g, %.9g, S);\n"
			"float q = saturate(r / p) * %.9g + saturate((r - p) / (i - p)) * %.9g + saturate((r - i) / (0.5 - i)) * %.9g;\n"
			"return 0.5 + d * (r > 0 ? q / r : 1);"),
			P[0], P[1], I[0], I[1], P[i], I[i] - P[i], 0.5 - I[i]);
		C->Inputs.Reset();
		for (const TCHAR* In : {TEXT("UV"), TEXT("S")})
		{
			FCustomInput& CI = C->Inputs.AddDefaulted_GetRef();
			CI.InputName = In;
		}
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(UV, TEXT(""), C, TEXT("UV")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(BodySex, TEXT(""), C, TEXT("S"));
		Out[i] = C;
	}
}

/**
 * M_CCGP_Eye (the eyeballs): lerp(Eye_Male, Eye_Female, BodySex) with the irises lined up (EyeUVs), no skin tone;
 * Clear Coat shading: a glossy coat (the wet cornea, ClearCoatRoughness) over a satin sclera / iris (Roughness, low
 * Specular: the reflection is the coat's), as the Blender material.
 */
UMaterial* EyeMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale, const FString& TexDir)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_Eye"), MSM_ClearCoat);
	if (!M)
	{
		return nullptr;
	}
	bool bUVs = true;
	UMaterialExpression* UVs[2];
	EyeUVs(M, TexDir, UVs, bUVs);
	bool bOk = false;
	UMaterialExpressionLinearInterpolate* Lerp = SexBlend(M, TEXT("Eye"), DefaultMale, DefaultFemale, bOk, nullptr, UVs);
	bOk = bOk && bUVs;
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), 0.35f, -1, 550);
	UMaterialExpressionScalarParameter* Coat = Scalar(M, TEXT("ClearCoat"), 1.f, -1, 650);
	UMaterialExpressionScalarParameter* CoatRoughness = Scalar(M, TEXT("ClearCoatRoughness"), 0.03f, -1, 750);
	UMaterialExpressionScalarParameter* Specular = Scalar(M, TEXT("Specular"), 0.1f, -1, 850);
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Lerp, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Coat, TEXT(""), MP_CustomData0) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(CoatRoughness, TEXT(""), MP_CustomData1) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Specular, TEXT(""), MP_Specular);
	return Finish(M, bOk);
}

/**
 * M_CCGP_Brow / M_CCGP_Lash / M_CCGP_Hair (the brow and lash cards and the scalp hair shell, scripts/build_brows.py,
 * build_lashes.py, build_hair.py): lerp(<Prefix>_Male, <Prefix>_Female, BodySex), colour = the hair map's RGB,
 * opacity mask = its alpha (Masked, dithered), no skin tone; the lashes two-sided; as the Blender materials.
 */
UMaterial* HairMaterial(const FString& Name, const TCHAR* Prefix, bool bTwoSided, float DefaultRoughness,
	UTexture2D* DefaultMale, UTexture2D* DefaultFemale)
{
	UMaterial* M = NewMaterial(Name, MSM_DefaultLit);
	if (!M)
	{
		return nullptr;
	}
	M->TwoSided = bTwoSided;
	M->BlendMode = BLEND_Masked;
	M->OpacityMaskClipValue = 0.4f;
	M->DitherOpacityMask = true;
	bool bOk = false;
	UMaterialExpressionLinearInterpolate* Alpha = nullptr;
	UMaterialExpressionLinearInterpolate* Lerp = SexBlend(M, Prefix, DefaultMale, DefaultFemale, bOk, &Alpha);
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), DefaultRoughness, -1, 550);
	UMaterialExpressionScalarParameter* Specular = Scalar(M, TEXT("Specular"), 0.3f, -1, 650);
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Lerp, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Alpha, TEXT(""), MP_OpacityMask) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Specular, TEXT(""), MP_Specular);
	return Finish(M, bOk);
}

/**
 * M_CCGP_Mouth (the mouth bag, teeth and tongue, scripts/build_mouth.py): lerp(Mouth_Male, Mouth_Female, BodySex), no
 * skin tone; wet (low Roughness), as the Blender material.
 */
UMaterial* MouthMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_Mouth"), MSM_DefaultLit);
	if (!M)
	{
		return nullptr;
	}
	bool bOk = false;
	UMaterialExpressionLinearInterpolate* Lerp = SexBlend(M, TEXT("Mouth"), DefaultMale, DefaultFemale, bOk);
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), 0.3f, -1, 550);
	UMaterialExpressionScalarParameter* Specular = Scalar(M, TEXT("Specular"), 0.4f, -1, 650);
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Lerp, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Specular, TEXT(""), MP_Specular);
	return Finish(M, bOk);
}

/** instance of Parent with <Prefix>_Male / <Prefix>_Female set */
UMaterialInstanceConstant* SexInstance(UMaterial* Parent, const FString& Name, const TCHAR* Prefix, UTexture2D* Male,
	UTexture2D* Female)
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
	UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, FName(FString(Prefix) + TEXT("_Male")), Male);
	UMaterialEditingLibrary::SetMaterialInstanceTextureParameterValue(MI, FName(FString(Prefix) + TEXT("_Female")), Female);
	UMaterialEditingLibrary::UpdateMaterialInstance(MI);
	return MI;
}

/** A reimport keeps the asset's material slots that the FBX no longer has (an old "Ear" slot): drop the slots no
 *  section of any LOD uses and remap the section and LOD material indices. */
void RemoveUnusedSlots(USkeletalMesh* Mesh)
{
	FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	TArray<FSkeletalMaterial>& Materials = Mesh->GetMaterials();
	TArray<bool> Used;
	Used.Init(false, Materials.Num());
	for (int32 L = 0; L < Model->LODModels.Num(); ++L)
	{
		const FSkeletalMeshLODInfo* Info = Mesh->GetLODInfo(L);
		for (int32 S = 0; S < Model->LODModels[L].Sections.Num(); ++S)
		{
			int32 I = Model->LODModels[L].Sections[S].MaterialIndex;
			if (Info && Info->LODMaterialMap.IsValidIndex(S) && Info->LODMaterialMap[S] != INDEX_NONE)
			{
				I = Info->LODMaterialMap[S];
			}
			if (Used.IsValidIndex(I))
			{
				Used[I] = true;
			}
		}
	}
	TArray<int32> Remap;
	TArray<FSkeletalMaterial> Kept;
	for (int32 I = 0; I < Materials.Num(); ++I)
	{
		Remap.Add(Used[I] ? Kept.Num() : INDEX_NONE);
		if (Used[I])
		{
			Kept.Add(Materials[I]);
		}
		else
		{
			UE_LOG(LogCCGP, Display, TEXT("%s: removing unused material slot %s"), *Mesh->GetName(),
				*Materials[I].MaterialSlotName.ToString());
		}
	}
	if (Kept.Num() == Materials.Num())
	{
		return;
	}
	Mesh->Modify();
	for (int32 L = 0; L < Model->LODModels.Num(); ++L)
	{
		for (FSkelMeshSection& Section : Model->LODModels[L].Sections)
		{
			if (Remap.IsValidIndex(Section.MaterialIndex) && Remap[Section.MaterialIndex] != INDEX_NONE)
			{
				Section.MaterialIndex = (uint16)Remap[Section.MaterialIndex];
			}
		}
		if (FSkeletalMeshLODInfo* Info = Mesh->GetLODInfo(L))
		{
			for (int32& I : Info->LODMaterialMap)
			{
				if (Remap.IsValidIndex(I))
				{
					I = Remap[I];
				}
			}
		}
	}
	Materials = Kept;
	Mesh->PostEditChange();
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();
	for (int32 L = 0; L < Model->LODModels.Num(); ++L)
	{
		for (const FSkelMeshSection& Section : Model->LODModels[L].Sections)
		{
			UE_LOG(LogCCGP, Display, TEXT("%s: LOD %d section -> slot %s"), *Mesh->GetName(), L,
				Mesh->GetMaterials().IsValidIndex(Section.MaterialIndex)
					? *Mesh->GetMaterials()[Section.MaterialIndex].MaterialSlotName.ToString() : TEXT("?"));
		}
	}
}

/** slot "Head..." -> Head, "Body..." -> Body, "Eye..." -> Eye, "Brow..." -> Brow, "Lash..." -> Lash, "Hair..." -> Hair,
 * "Mouth..." -> Mouth */
void AssignMaterials(USkeletalMesh* Mesh, UMaterialInterface* Head, UMaterialInterface* Body, UMaterialInterface* Eye,
	UMaterialInterface* Brow, UMaterialInterface* Lash, UMaterialInterface* Hair, UMaterialInterface* Mouth)
{
	RemoveUnusedSlots(Mesh);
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
		else if (S.StartsWith(TEXT("Eye")))
		{
			Slot.MaterialInterface = Eye;
		}
		else if (S.StartsWith(TEXT("Brow")))
		{
			Slot.MaterialInterface = Brow;
		}
		else if (S.StartsWith(TEXT("Lash")))
		{
			Slot.MaterialInterface = Lash;
		}
		else if (S.StartsWith(TEXT("Hair")))
		{
			Slot.MaterialInterface = Hair;
		}
		else if (S.StartsWith(TEXT("Mouth")))
		{
			Slot.MaterialInterface = Mouth;
		}
		else
		{
			UE_LOG(LogCCGP, Warning, TEXT("%s: unknown material slot %s"), *Mesh->GetName(), *S);
		}
	}
	Mesh->PostEditChange();
}

/** LODs 1..: the base LOD reduced to these shares of its triangles, shown below these screen sizes. Morph targets
 *  are carried over; welding kept below the lips' 0.2 mm gap (the default 1 mm would close the mouth for good); the
 *  imported normals and all 8 bone influences kept. */
const float LODTriangles[] = {0.5f, 0.25f, 0.125f};
const float LODScreenSize[] = {1.0f, 0.5f, 0.25f, 0.125f};
const int32 HideFromLOD = 2;

void MakeLODs(USkeletalMesh* Mesh)
{
	const ITargetPlatform* Platform = GetTargetPlatformManagerRef().GetRunningTargetPlatform();
	FSkeletalMeshUpdateContext Context;
	Context.SkeletalMesh = Mesh;
	while (Mesh->GetLODNum() > 1)
	{
		FLODUtilities::RemoveLOD(Context, Mesh->GetLODNum() - 1);
	}
	Mesh->Modify();
	Mesh->GetLODInfo(0)->ScreenSize = LODScreenSize[0];
	for (int32 L = 1; L <= UE_ARRAY_COUNT(LODTriangles); ++L)
	{
		FSkeletalMeshLODInfo& Info = Mesh->AddLODInfo();
		Info.ScreenSize = LODScreenSize[L];
		Info.LODHysteresis = 0.02f;
		FSkeletalMeshOptimizationSettings& R = Info.ReductionSettings;
		R.TerminationCriterion = SMTC_NumOfTriangles;
		R.NumOfTrianglesPercentage = LODTriangles[L - 1];
		R.BaseLOD = 0;
		R.bRemapMorphTargets = true;
		R.bRecalcNormals = false;
		R.WeldingThreshold = 0.001f;
		R.MaxBonesPerVertex = 8;
		FLODUtilities::SimplifySkeletalMeshLOD(Context, L, Platform);
	}
	// from HideFromLOD on, the mouth interior and the lash cards are hidden: the reduced cheeks cut inwards by more
	// than the bag's 1.5 mm clearance (it would show through), and the cards break up; both are a few pixels there
	FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	for (int32 L = HideFromLOD; L < Model->LODModels.Num(); ++L)
	{
		for (FSkelMeshSection& S : Model->LODModels[L].Sections)
		{
			const FString Slot = Mesh->GetMaterials().IsValidIndex(S.MaterialIndex)
				? Mesh->GetMaterials()[S.MaterialIndex].MaterialSlotName.ToString() : FString();
			if (Slot.StartsWith(TEXT("Mouth")) || Slot.StartsWith(TEXT("Lash")))
			{
				S.bDisabled = true;
				if (FSkelMeshSourceSectionUserData* U = Model->LODModels[L].UserSectionsData.Find(S.OriginalDataSectionIndex))
				{
					U->bDisabled = true;
				}
			}
		}
	}
	Mesh->PostEditChange();
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();
	for (int32 L = 0; L < Model->LODModels.Num(); ++L)
	{
		TArray<FString> Hidden;
		for (const FSkelMeshSection& S : Model->LODModels[L].Sections)
		{
			if (S.bDisabled && Mesh->GetMaterials().IsValidIndex(S.MaterialIndex))
			{
				Hidden.Add(Mesh->GetMaterials()[S.MaterialIndex].MaterialSlotName.ToString());
			}
		}
		int32 Morphs = 0;
		for (UMorphTarget* T : Mesh->GetMorphTargets())
		{
			Morphs += T->GetMorphTargetDeltas(L).Num() > 0;
		}
		UE_LOG(LogCCGP, Display, TEXT("%s LOD %d: %d verts, %d tris, %d morph targets with data, screen size %.3f%s%s"),
			*Mesh->GetName(), L, Model->LODModels[L].NumVertices, Model->LODModels[L].IndexBuffer.Num() / 3, Morphs,
			Mesh->GetLODInfo(L)->ScreenSize.Default, Hidden.Num() ? TEXT(", hidden: ") : TEXT(""),
			*FString::Join(Hidden, TEXT(", ")));
	}
}

/** LOD L as OBJ (cm, UE axes; material per section; hidden sections left out) with the morph targets at Weights */
void WriteObj(USkeletalMesh* Mesh, int32 L, const TMap<FName, float>& Weights, const FString& File)
{
	const FSkeletalMeshLODModel& LOD = Mesh->GetImportedModel()->LODModels[L];
	TArray<FVector3f> Q;
	TArray<FVector2f> UV;
	for (const FSkelMeshSection& S : LOD.Sections)
	{
		for (const FSoftSkinVertex& V : S.SoftVertices)
		{
			Q.Add(V.Position);
			UV.Add(V.UVs[0]);
		}
	}
	for (const TPair<FName, float>& W : Weights)
	{
		UMorphTarget* T = Mesh->FindMorphTarget(W.Key);
		if (!T || W.Value == 0.f)
		{
			continue;
		}
		for (const FMorphTargetDelta& D : T->GetMorphTargetDeltas(L))
		{
			if (Q.IsValidIndex(D.SourceIdx))
			{
				Q[D.SourceIdx] += D.PositionDelta * W.Value;
			}
		}
	}
	FString Obj;
	for (const FVector3f& V : Q)
	{
		Obj += FString::Printf(TEXT("v %f %f %f\n"), V.X, V.Y, V.Z);
	}
	for (const FVector2f& T : UV)
	{
		Obj += FString::Printf(TEXT("vt %f %f\n"), T.X, 1.0f - T.Y);
	}
	for (const FSkelMeshSection& S : LOD.Sections)
	{
		if (S.bDisabled)
		{
			continue;
		}
		Obj += FString::Printf(TEXT("usemtl %s\n"), Mesh->GetMaterials().IsValidIndex(S.MaterialIndex)
			? *Mesh->GetMaterials()[S.MaterialIndex].MaterialSlotName.ToString() : TEXT("none"));
		for (uint32 t = 0; t < S.NumTriangles; ++t)
		{
			const uint32 I = S.BaseIndex + 3 * t;
			const uint32 A = LOD.IndexBuffer[I] + 1, B = LOD.IndexBuffer[I + 1] + 1, C = LOD.IndexBuffer[I + 2] + 1;
			Obj += FString::Printf(TEXT("f %u/%u %u/%u %u/%u\n"), A, A, B, B, C, C);
		}
	}
	FFileHelper::SaveStringToFile(Obj, *File);
}

/** -DumpLODs=<dir>: each LOD as <dir>/<mesh>_LOD<n>[_<morph>].obj (cm, UE axes; material per section), with the
 *  morph targets listed in -DumpMorphs=a,b applied at weight 1; hidden sections left out (a check of the reduction,
 *  read by Blender) */
void DumpLODs(USkeletalMesh* Mesh, const FString& Dir, const TArray<FString>& MorphNames)
{
	const FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	TArray<FString> Variants = MorphNames;
	Variants.Insert(FString(), 0);
	for (int32 L = 0; L < Model->LODModels.Num(); ++L)
	{
		for (const FString& Morph : Variants)
		{
			TMap<FName, float> Weights;
			if (!Morph.IsEmpty())
			{
				if (!Mesh->FindMorphTarget(FName(*Morph)))
				{
					UE_LOG(LogCCGP, Warning, TEXT("no morph target %s"), *Morph);
					continue;
				}
				Weights.Add(FName(*Morph), 1.f);
			}
			WriteObj(Mesh, L, Weights, Dir / FString::Printf(TEXT("%s_LOD%d%s.obj"), *Mesh->GetName(), L,
				Morph.IsEmpty() ? TEXT("") : *(TEXT("_") + Morph)));
		}
	}
	UE_LOG(LogCCGP, Display, TEXT("%s: LODs written to %s"), *Mesh->GetName(), *Dir);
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

/** component-space joint offsets (cm) -> the local (parent-space) translations of Base's skeleton */
TArray<FCCGPBoneOffset> LocalOffsets(const FReferenceSkeleton& RB, const TArray<FTransform>& CB, const TArray<FVector>& World,
	const FString& Label)
{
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
	UE_LOG(LogCCGP, Display, TEXT("joint offsets %s: %d bones, largest move %s %.1f cm"), *Label, Out.Num(), *MaxBone.ToString(),
		MaxMove);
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
	return LocalOffsets(RB, CB, World, TEXT("Body_Sex"));
}

/** output/ccgp_joint_offsets.json (scripts/build_params.py): per morph target, the joints' offsets at value 1 in
 *  Blender world space (m). The axis convention is taken from the file's rest joints against Base's skeleton. */
TMap<FName, TArray<FCCGPBoneOffset>> FileJointOffsets(const USkeletalMesh* Base, const FString& File)
{
	TMap<FName, TArray<FCCGPBoneOffset>> Out;
	FString Text;
	TSharedPtr<FJsonObject> Root;
	if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root)
		|| !Root.IsValid())
	{
		UE_LOG(LogCCGP, Warning, TEXT("no %s: only Body_Sex moves the joints"), *File);
		return Out;
	}
	auto Vec = [](const TSharedPtr<FJsonValue>& V)
	{
		const TArray<TSharedPtr<FJsonValue>>& A = V->AsArray();
		return FVector(A[0]->AsNumber(), A[1]->AsNumber(), A[2]->AsNumber()) * 100.0;
	};
	const FReferenceSkeleton& RB = Base->GetRefSkeleton();
	const TArray<FTransform> CB = ComponentSpace(RB);
	const TSharedPtr<FJsonObject>& Rest = Root->GetObjectField(TEXT("rest"));
	// Blender -> UE component space: per-axis signs (the FBX import may mirror an axis), the smallest error wins
	FVector Best = FVector::OneVector;
	double BestErr = TNumericLimits<double>::Max();
	for (int32 k = 0; k < 8; ++k)
	{
		const FVector S(k & 1 ? -1 : 1, k & 2 ? -1 : 1, k & 4 ? -1 : 1);
		double Err = 0;
		int32 N = 0;
		for (const TPair<FString, TSharedPtr<FJsonValue>>& R : Rest->Values)
		{
			const int32 i = RB.FindBoneIndex(FName(*R.Key));
			if (i != INDEX_NONE)
			{
				Err += FVector::Dist(CB[i].GetLocation(), Vec(R.Value) * S);
				++N;
			}
		}
		Err /= FMath::Max(N, 1);
		if (Err < BestErr)
		{
			BestErr = Err;
			Best = S;
		}
	}
	if (BestErr > 0.5)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: rest joints do not match SKM_CCGP_Base (mean error %.2f cm)"), *File, BestErr);
		return Out;
	}
	UE_LOG(LogCCGP, Display, TEXT("%s: axes x %+.0f y %+.0f z %+.0f, rest joints within %.3f cm"), *FPaths::GetCleanFilename(File),
		Best.X, Best.Y, Best.Z, BestErr);
	for (const TPair<FString, TSharedPtr<FJsonValue>>& M : Root->GetObjectField(TEXT("offsets"))->Values)
	{
		TArray<FVector> World;
		World.Init(FVector::ZeroVector, RB.GetNum());
		for (const TPair<FString, TSharedPtr<FJsonValue>>& B : M.Value->AsObject()->Values)
		{
			const int32 i = RB.FindBoneIndex(FName(*B.Key));
			if (i != INDEX_NONE)
			{
				World[i] = Vec(B.Value) * Best;
			}
		}
		Out.Add(FName(*M.Key), LocalOffsets(RB, CB, World, M.Key));
	}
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

UAnimBlueprint* PostProcessBlueprint(USkeleton* Skeleton, USkeletalMesh* Preview,
	const TArray<TPair<FName, TArray<FCCGPBoneOffset>>>& Joints)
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
	// Input Pose -> CCGP Body Joints (one per morph target: Body_Sex, Body_Height, ...) -> CCGP Face Guard -> Output
	const int32 Step = 350;
	FGraphNodeCreator<UAnimGraphNode_LinkedInputPose> InputCreator(*Graph);
	UAnimGraphNode_LinkedInputPose* Input = InputCreator.CreateNode();
	Input->NodePosX = Root->NodePosX - Step * (Joints.Num() + 2);
	Input->NodePosY = Root->NodePosY;
	InputCreator.Finalize();
	const UEdGraphSchema* Schema = Graph->GetSchema();
	UEdGraphNode* Prev = Input;
	bool bLinked = true;
	FString Chain = TEXT("Input Pose");
	for (int32 k = 0; k < Joints.Num(); ++k)
	{
		FGraphNodeCreator<UAnimGraphNode_CCGPBodySex> Creator(*Graph);
		UAnimGraphNode_CCGPBodySex* Node = Creator.CreateNode();
		Node->Node.MorphTarget = Joints[k].Key;
		Node->Node.Offsets = Joints[k].Value;
		Node->NodePosX = Root->NodePosX - Step * (Joints.Num() + 1 - k);
		Node->NodePosY = Root->NodePosY;
		Creator.Finalize();
		bLinked &= Schema->TryCreateConnection(FirstOutput(Prev), Node->FindPin(TEXT("Source")));
		Prev = Node;
		Chain += FString::Printf(TEXT(" -> CCGP Body Joints (%s)"), *Joints[k].Key.ToString());
	}
	FGraphNodeCreator<UAnimGraphNode_CCGPFaceGuard> GuardCreator(*Graph);
	UAnimGraphNode_CCGPFaceGuard* Guard = GuardCreator.CreateNode();
	Guard->NodePosX = Root->NodePosX - Step;
	Guard->NodePosY = Root->NodePosY;
	GuardCreator.Finalize();
	bLinked &= Schema->TryCreateConnection(FirstOutput(Prev), Guard->FindPin(TEXT("Source"))) &&
		Schema->TryCreateConnection(FirstOutput(Guard), Root->FindPin(TEXT("Result")));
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
	UE_LOG(LogCCGP, Display, TEXT("built %s: %s -> CCGP Face Guard -> Output Pose"), *ABP->GetPathName(), *Chain);
	return ABP;
}

/** scripts/face_test.json: {"fps": 30, "keys": [{"t": seconds, "label": "...", "pose": {"curve": value, ...}}, ...],
 *  "samples": [seconds, ...]}; every curve keyed at every key (absent: 0), linear in between */
struct FFaceTest
{
	float Fps = 30.f;
	TArray<float> Times;
	TArray<FString> Labels;
	TArray<TMap<FName, float>> Poses;
	TArray<FName> Curves;
	TArray<float> Samples;

	float Raw(FName Curve, float T) const
	{
		for (int32 i = 1; i < Times.Num(); ++i)
		{
			if (T <= Times[i])
			{
				const float S = FMath::Clamp((T - Times[i - 1]) / FMath::Max(Times[i] - Times[i - 1], 1e-6f), 0.f, 1.f);
				return FMath::Lerp(Poses[i - 1].FindRef(Curve), Poses[i].FindRef(Curve), S);
			}
		}
		return Poses.Num() ? Poses.Last().FindRef(Curve) : 0.f;
	}

	FString Label(float T) const
	{
		int32 Best = 0;
		for (int32 i = 0; i < Times.Num(); ++i)
		{
			if (FMath::Abs(Times[i] - T) < FMath::Abs(Times[Best] - T))
			{
				Best = i;
			}
		}
		return Labels.IsValidIndex(Best) ? Labels[Best] : FString();
	}
};

bool LoadFaceTest(const FString& File, FFaceTest& Out)
{
	FString Text;
	TSharedPtr<FJsonObject> Root;
	if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root)
		|| !Root.IsValid())
	{
		UE_LOG(LogCCGP, Error, TEXT("could not read %s"), *File);
		return false;
	}
	Out.Fps = float(Root->GetNumberField(TEXT("fps")));
	for (const TSharedPtr<FJsonValue>& K : Root->GetArrayField(TEXT("keys")))
	{
		const TSharedPtr<FJsonObject>& O = K->AsObject();
		Out.Times.Add(float(O->GetNumberField(TEXT("t"))));
		Out.Labels.Add(O->GetStringField(TEXT("label")));
		TMap<FName, float>& Pose = Out.Poses.AddDefaulted_GetRef();
		for (const TPair<FString, TSharedPtr<FJsonValue>>& V : O->GetObjectField(TEXT("pose"))->Values)
		{
			Pose.Add(FName(*V.Key), float(V.Value->AsNumber()));
			Out.Curves.AddUnique(FName(*V.Key));
		}
	}
	const TArray<TSharedPtr<FJsonValue>>* Samples = nullptr;
	if (Root->TryGetArrayField(TEXT("samples"), Samples))
	{
		for (const TSharedPtr<FJsonValue>& V : *Samples)
		{
			Out.Samples.Add(float(V->AsNumber()));
		}
	}
	else
	{
		Out.Samples = Out.Times;
	}
	return Out.Times.Num() > 1;
}

/** A_CCGP_FaceTest: the test's curves as an animation on the skeleton (no bone tracks: the reference pose) */
UAnimSequence* FaceTestSequence(const FFaceTest& Test, USkeleton* Skeleton, USkeletalMesh* Preview)
{
	const FString Name = TEXT("A_CCGP_FaceTest");
	UAnimSequence* Seq = LoadAsset<UAnimSequence>(Name);
	if (!Seq)
	{
		UPackage* Package = CreatePackage(*(FString(DestPath) / Name));
		Seq = NewObject<UAnimSequence>(Package, *Name, RF_Public | RF_Standalone);
		FAssetRegistryModule::AssetCreated(Seq);
	}
	Seq->Modify();
	Seq->SetSkeleton(Skeleton);
	Seq->SetPreviewMesh(Preview);
	IAnimationDataController& Ctrl = Seq->GetController();
	Ctrl.InitializeModel();
	Ctrl.OpenBracket(FText::FromString(TEXT("CCGP face test")), false);
	const int32 Fps = FMath::RoundToInt(Test.Fps);
	Ctrl.SetFrameRate(FFrameRate(Fps, 1), false);
	Ctrl.SetNumberOfFrames(FFrameNumber(FMath::RoundToInt(Test.Times.Last() * Fps)), false);
	Ctrl.RemoveAllCurvesOfType(ERawCurveTrackTypes::RCT_Float, false);
	for (const FName Curve : Test.Curves)
	{
		const FAnimationCurveIdentifier Id(Curve, ERawCurveTrackTypes::RCT_Float);
		Ctrl.AddCurve(Id, AACF_DefaultCurve, false);
		TArray<FRichCurveKey> Keys;
		for (int32 i = 0; i < Test.Times.Num(); ++i)
		{
			FRichCurveKey& K = Keys.Emplace_GetRef(Test.Times[i], Test.Poses[i].FindRef(Curve));
			K.InterpMode = RCIM_Linear;
		}
		Ctrl.SetCurveKeys(Id, Keys, false);
	}
	Ctrl.NotifyPopulated();
	Ctrl.CloseBracket(false);
	Seq->CacheDerivedDataForCurrentPlatform();
	UE_LOG(LogCCGP, Display, TEXT("built %s: %d curves, %.1f s"), *Seq->GetPathName(), Test.Curves.Num(), Test.Times.Last());
	return Seq;
}

/** -FaceTest=<dir>: the mesh plays A_CCGP_FaceTest (through its post-process blueprint: the face guard) in a preview
 *  world; at each sample the morph target curves before (the test's own) and after the guard are logged and LOD 0
 *  with the final weights written as <dir>/<mesh>_face_<nn>_<label>.obj */
void RunFaceTest(USkeletalMesh* Mesh, UAnimSequence* Seq, const FFaceTest& Test, const FString& Dir)
{
	UWorld* World = UWorld::CreateWorld(EWorldType::EditorPreview, false, TEXT("CCGPFaceTest"));
	FWorldContext& Context = GEngine->CreateNewWorldContext(EWorldType::EditorPreview);
	Context.SetCurrentWorld(World);
	ASkeletalMeshActor* Actor = World->SpawnActor<ASkeletalMeshActor>();
	USkeletalMeshComponent* Comp = Actor->GetSkeletalMeshComponent();
	Comp->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	Comp->SetSkeletalMesh(Mesh);
	Comp->SetAnimationMode(EAnimationMode::AnimationSingleNode);
	Comp->InitAnim(true);
	UAnimSingleNodeInstance* Single = Comp->GetSingleNodeInstance();
	if (!Single)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: no single node instance"), *Mesh->GetName());
		return;
	}
	Single->SetAnimationAsset(Seq, false);
	Single->SetPlaying(false);
	if (!Comp->GetPostProcessInstance())
	{
		UE_LOG(LogCCGP, Warning, TEXT("%s: no post-process instance (the face guard does not run)"), *Mesh->GetName());
	}
	for (int32 i = 0; i < Test.Samples.Num(); ++i)
	{
		const float T = Test.Samples[i];
		Single->SetPosition(T, false);
		Comp->TickAnimation(0.f, false);
		Comp->RefreshBoneTransforms();
		const UAnimInstance* Inst = Comp->GetPostProcessInstance() ? Comp->GetPostProcessInstance() : Comp->GetAnimInstance();
		TMap<FName, float> Final = Inst ? Inst->GetAnimationCurveList(EAnimCurveType::MorphTargetCurve) : TMap<FName, float>();
		TArray<FString> Parts;
		TSet<FName> Names(Test.Curves);
		for (const TPair<FName, float>& W : Final)
		{
			Names.Add(W.Key);
		}
		for (const FName N : Names)
		{
			const float R = Test.Raw(N, T), F = Final.FindRef(N);
			if (FMath::Abs(R - F) > 1e-3f)
			{
				Parts.Add(FString::Printf(TEXT("%s %.2f->%.2f"), *N.ToString(), R, F));
			}
			else if (F > 1e-3f)
			{
				Parts.Add(FString::Printf(TEXT("%s %.2f"), *N.ToString(), F));
			}
		}
		const FString Label = Test.Label(T);
		UE_LOG(LogCCGP, Display, TEXT("face test %s %5.2f s %-10s %d curves: %s"), *Mesh->GetName(), T, *Label, Final.Num(),
			*FString::Join(Parts, TEXT(", ")));
		// the material curves (the wrinkle weights) as the Head material's dynamic instance sees them
		const int32 HeadSlot = Comp->GetMaterialIndex(TEXT("Head"));
		if (UMaterialInstanceDynamic* MID = Cast<UMaterialInstanceDynamic>(Comp->GetMaterial(FMath::Max(HeadSlot, 0))))
		{
			TArray<FString> MParts;
			for (const TPair<FName, float>& C : Inst ? Inst->GetAnimationCurveList(EAnimCurveType::MaterialCurve) : TMap<FName, float>())
			{
				float V = 0.f;
				if (MID->GetScalarParameterValue(FHashedMaterialParameterInfo(C.Key), V) && V > 1e-3f)
				{
					MParts.Add(FString::Printf(TEXT("%s %.2f"), *C.Key.ToString(), V));
				}
			}
			UE_LOG(LogCCGP, Display, TEXT("face test %s %5.2f s material: %s"), *Mesh->GetName(), T, *FString::Join(MParts, TEXT(", ")));
		}
		else if (i == 0)
		{
			UE_LOG(LogCCGP, Warning, TEXT("face test %s: no dynamic Head material (no material curves applied)"), *Mesh->GetName());
		}
		WriteObj(Mesh, 0, Final, Dir / FString::Printf(TEXT("%s_face_%02d_%s.obj"), *Mesh->GetName(), i, *Label));
	}
	World->DestroyWorld(false);
	GEngine->DestroyWorldContext(World);
}

/** -BodyTest: the base mesh in a preview world with body morph targets set (through its post-process blueprint: the
 *  CCGP Body Joints nodes); logs the joints' component-space positions (cm) per case */
void RunBodyTest(USkeletalMesh* Mesh)
{
	UWorld* World = UWorld::CreateWorld(EWorldType::EditorPreview, false, TEXT("CCGPBodyTest"));
	FWorldContext& Context = GEngine->CreateNewWorldContext(EWorldType::EditorPreview);
	Context.SetCurrentWorld(World);
	ASkeletalMeshActor* Actor = World->SpawnActor<ASkeletalMeshActor>();
	USkeletalMeshComponent* Comp = Actor->GetSkeletalMeshComponent();
	Comp->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	Comp->SetSkeletalMesh(Mesh);
	Comp->SetAnimationMode(EAnimationMode::AnimationSingleNode);
	Comp->InitAnim(true);
	const TCHAR* Bones[] = {TEXT("pelvis"), TEXT("head"), TEXT("hand_l"), TEXT("foot_l"), TEXT("ik_foot_l"), TEXT("ik_hand_r")};
	TArray<TPair<FString, TMap<FName, float>>> Cases;
	const FName Sex(TEXT("Body_Sex")), Height(TEXT("Body_Height"));
	Cases.Emplace(TEXT("rest"), TMap<FName, float>());
	Cases.Emplace(TEXT("tall"), TMap<FName, float>({{Height, 1.f}}));
	Cases.Emplace(TEXT("short"), TMap<FName, float>({{Height, -1.f}}));
	Cases.Emplace(TEXT("female"), TMap<FName, float>({{Sex, 1.f}}));
	Cases.Emplace(TEXT("female_tall"), TMap<FName, float>({{Sex, 1.f}, {Height, 1.f}}));
	for (const TPair<FString, TMap<FName, float>>& C : Cases)
	{
		Comp->ClearMorphTargets();
		for (const TPair<FName, float>& W : C.Value)
		{
			Comp->SetMorphTarget(W.Key, W.Value);
		}
		Comp->TickAnimation(0.f, false);
		Comp->RefreshBoneTransforms();
		TArray<FString> Parts;
		for (const TCHAR* B : Bones)
		{
			const FVector L = Comp->GetBoneLocation(B, EBoneSpaces::ComponentSpace);
			Parts.Add(FString::Printf(TEXT("%s (%.1f %.1f %.1f)"), B, L.X, L.Y, L.Z));
		}
		UE_LOG(LogCCGP, Display, TEXT("body test %-12s %s"), *C.Key, *FString::Join(Parts, TEXT(", ")));
	}
	// CCGP Set Expressions (the blueprint path): the morph targets and the Head material's wrinkle parameters
	Comp->ClearMorphTargets();
	const TMap<FName, double> Expr = {{TEXT("browInnerUp"), 1.0}, {TEXT("mouthSmileLeft"), 0.5}};
	UCCGPFunctionLibrary::SetExpressions(Comp, Expr);
	UMaterialInstanceDynamic* MID = UCCGPFunctionLibrary::HeadMaterial(Comp);
	TArray<FString> EParts;
	for (const TPair<FName, double>& E : Expr)
	{
		float V = -1.f;
		if (MID)
		{
			MID->GetScalarParameterValue(FHashedMaterialParameterInfo(E.Key), V);
		}
		EParts.Add(FString::Printf(TEXT("%s morph %.2f material %.2f"), *E.Key.ToString(), Comp->GetMorphTarget(E.Key), V));
	}
	UE_LOG(LogCCGP, Display, TEXT("expression test: Head slot %d (%s): %s"), Comp->GetMaterialIndex(TEXT("Head")),
		MID ? *GetNameSafe(MID->Parent) : TEXT("no dynamic instance"), *FString::Join(EParts, TEXT(", ")));
	World->DestroyWorld(false);
	GEngine->DestroyWorldContext(World);
}

/** output/grooms/hair_colors.json (scripts/export_grooms.py): the styles, the meshes, the colour presets and constants of
 *  the Blender hair material (build_hair_groom.py) */
struct FHairColors
{
	TArray<FString> Styles, StyleNames, Meshes;
	TArray<FString> PresetNames;
	TArray<FVector3f> Presets;
	FVector3f Eumelanin, Pheomelanin;
	float AbsorptionBase = 0.f, StrandVar = 0.f, TipLight = 0.f, TipScale = 1.f, LenCutRand = 0.88f, Roughness = 0.3f;
	TMap<FString, float> Defaults;
};

bool LoadHairColors(const FString& File, FHairColors& Out)
{
	FString Text;
	TSharedPtr<FJsonObject> J;
	if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), J) || !J)
	{
		return false;
	}
	auto Vec = [](const TArray<TSharedPtr<FJsonValue>>& A)
	{
		return FVector3f(A[0]->AsNumber(), A[1]->AsNumber(), A[2]->AsNumber());
	};
	for (const TSharedPtr<FJsonValue>& V : J->GetArrayField(TEXT("styles")))
	{
		Out.Styles.Add(V->AsObject()->GetStringField(TEXT("key")));
		Out.StyleNames.Add(V->AsObject()->GetStringField(TEXT("name")));
	}
	for (const TSharedPtr<FJsonValue>& V : J->GetArrayField(TEXT("meshes")))
	{
		Out.Meshes.Add(V->AsString());
	}
	for (const TSharedPtr<FJsonValue>& V : J->GetArrayField(TEXT("presets")))
	{
		Out.PresetNames.Add(V->AsObject()->GetStringField(TEXT("name")));
		Out.Presets.Add(Vec(V->AsObject()->GetArrayField(TEXT("rgb"))));
	}
	Out.Eumelanin = Vec(J->GetArrayField(TEXT("eumelanin")));
	Out.Pheomelanin = Vec(J->GetArrayField(TEXT("pheomelanin")));
	Out.AbsorptionBase = J->GetNumberField(TEXT("absorption_base"));
	Out.StrandVar = J->GetNumberField(TEXT("strand_var"));
	Out.TipLight = J->GetNumberField(TEXT("tip_light"));
	J->TryGetNumberField(TEXT("tip_scale"), Out.TipScale);
	J->TryGetNumberField(TEXT("len_cut_rand"), Out.LenCutRand);
	Out.Roughness = J->GetNumberField(TEXT("roughness"));
	for (const TPair<FString, TSharedPtr<FJsonValue>>& D : J->GetObjectField(TEXT("defaults"))->Values)
	{
		Out.Defaults.Add(D.Key, D.Value->AsNumber());
	}
	return Out.Styles.Num() > 0 && Out.Presets.Num() > 0;
}

/**
 * M_CCGP_HairStrands, the grooms' material (Hair shading, hair strands usage): the colours of the Blender hair material
 * (build_hair_groom.py) from the Hair Attributes: HairColor 0 = Custom (Melanin, Redness: the absorption Cycles takes,
 * as a colour), else preset HairColor - 1; in locks (random per LockScale cell of the root's UV, under Locks) preset
 * LockColor; each strand a little darker or lighter (Seed); the tips lighter with Tips (U: along the strand). The
 * colour is a hair colour, as in Blender's direct colouring. All scalar parameters: per character, Set Scalar Parameter
 * Value on Materials on the groom component.
 */
UMaterial* HairStrandsMaterial(const FHairColors& HC)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_HairStrands"), MSM_Hair);
	if (!M)
	{
		return nullptr;
	}
	M->SetUsageByFlag(MATUSAGE_HairStrands, true);
	bool bOk = true;
	UMaterialExpressionCustom* Col = NewExpression<UMaterialExpressionCustom>(M, -400, 0);
	Col->Description = TEXT("Hair Colour");
	Col->OutputType = CMOT_Float3;
	Col->Inputs.Reset();
	FString Table;
	for (int32 i = 0; i < HC.Presets.Num(); ++i)
	{
		Table += FString::Printf(TEXT("%sfloat3(%g, %g, %g)"), i ? TEXT(", ") : TEXT(""), HC.Presets[i].X, HC.Presets[i].Y, HC.Presets[i].Z);
	}
	const int32 N = HC.Presets.Num();
	Col->Code = FString::Printf(TEXT(
		"const float3 P[%d] = {%s};\n"
		"float q = -log(max(1 - Melanin, 1e-4));\n"
		"float3 sig = q * ((1 - Redness) * float3(%g, %g, %g) + Redness * float3(%g, %g, %g));\n"
		"float3 custom = pow(float3(%g, %g, %g), sqrt(sig));\n"
		"int hc = (int)round(HairColor);\n"
		"float3 base = hc <= 0 ? custom : P[clamp(hc - 1, 0, %d)];\n"
		"float3 lockc = P[clamp((int)round(LockColor), 0, %d)];\n"
		"float2 cell = floor(RootUV * LockScale);\n"
		"float h = frac(sin(dot(cell, float2(12.9898, 78.233))) * 43758.5453);\n"
		"float3 c = h < Locks ? lockc : base;\n"
		"float p = (1 + (Seed - 0.5) * %g) * (1 - smoothstep(0.3, 1, U) * Tips * %g);\n"
		"return pow(max(c, 1e-6), p);"),
		N, *Table, HC.Eumelanin.X, HC.Eumelanin.Y, HC.Eumelanin.Z, HC.Pheomelanin.X, HC.Pheomelanin.Y, HC.Pheomelanin.Z,
		HC.AbsorptionBase, HC.AbsorptionBase, HC.AbsorptionBase, N - 1, N - 1, 2 * HC.StrandVar, HC.TipLight);
	UMaterialExpressionHairAttributes* Attr = NewExpression<UMaterialExpressionHairAttributes>(M, -900, 800);
	const TPair<const TCHAR*, float> Params[] = {
		{TEXT("HairColor"), HC.Defaults.FindRef(TEXT("Hair Color"))}, {TEXT("Melanin"), HC.Defaults.FindRef(TEXT("Melanin"))},
		{TEXT("Redness"), HC.Defaults.FindRef(TEXT("Melanin Redness"))}, {TEXT("LockColor"), HC.Defaults.FindRef(TEXT("Lock Color"))},
		{TEXT("Locks"), HC.Defaults.FindRef(TEXT("Locks"))}, {TEXT("Tips"), HC.Defaults.FindRef(TEXT("Lighter Tips"))},
		{TEXT("LockScale"), 60.f}};
	int32 Y = 0;
	for (const TPair<const TCHAR*, float>& P : Params)
	{
		UMaterialExpressionScalarParameter* E = Scalar(M, P.Key, P.Value, -1, Y);
		Y += 100;
		Col->Inputs.AddDefaulted_GetRef().InputName = P.Key;
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(E, TEXT(""), Col, P.Key);
	}
	const TPair<const TCHAR*, const TCHAR*> AttrInputs[] = {{TEXT("Seed"), TEXT("Seed")}, {TEXT("U"), TEXT("U")}, {TEXT("RootUV"), TEXT("Root UV")}};
	for (const TPair<const TCHAR*, const TCHAR*>& A : AttrInputs)
	{
		Col->Inputs.AddDefaulted_GetRef().InputName = A.Key;
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Attr, A.Value, Col, A.Key);
	}
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), HC.Roughness, -1, Y + 100);
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Col, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness);
	return Finish(M, bOk);
}

/** an Alembic groom (scripts/export_grooms.py: metres, Y up) -> <HairPath>/<Name> (replaced in place), converted to UE's
 *  axes and centimetres by Rotation / Scale */
UGroomAsset* ImportGroom(const FString& File, const FString& Name, const FVector& Rotation, const FVector& Scale)
{
	UAssetImportTask* Task = NewObject<UAssetImportTask>();
	Task->Filename = File;
	Task->DestinationPath = HairPath;
	Task->DestinationName = Name;
	Task->bReplaceExisting = true;
	Task->bAutomated = true;
	Task->bSave = false;
	UGroomImportOptions* Options = NewObject<UGroomImportOptions>();
	Options->ConversionSettings.Rotation = Rotation;
	Options->ConversionSettings.Scale = Scale;
	Task->Options = Options;
	FAssetToolsModule::GetModule().Get().ImportAssetTasks({Task});
	FAssetCompilingManager::Get().FinishAllCompilation();
	UGroomAsset* G = LoadObject<UGroomAsset>(nullptr, *FString::Printf(TEXT("%s/%s.%s"), HairPath, *Name, *Name), nullptr, LOAD_NoWarn | LOAD_Quiet);
	if (!G)
	{
		UE_LOG(LogCCGP, Error, TEXT("groom import failed: %s"), *File);
	}
	return G;
}

/** the groom against the mesh it is for: bounds, and how far the strand roots are from the mesh's vertices (a few cm:
 *  the roots sit on the hair shell; tens of cm: wrong axes). Returns the median root distance (cm). */
float CheckGroom(UGroomAsset* G, USkeletalMesh* Mesh)
{
	const FHairDescription D = G->GetHairDescription();
	TVertexAttributesConstRef<FVector3f> Pos = D.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
	TStrandAttributesConstRef<int> Count = D.StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::VertexCount);
	if (!Pos.IsValid() || !Count.IsValid())
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: no positions"), *G->GetName());
		return -1.f;
	}
	FBox3f Box(ForceInit);
	for (int32 i = 0; i < D.GetNumVertices(); ++i)
	{
		Box += Pos[FVertexID(i)];
	}
	TArray<FVector3f> MeshPos;
	FBox3f MeshBox(ForceInit);
	for (const FSkelMeshSection& S : Mesh->GetImportedModel()->LODModels[0].Sections)
	{
		for (const FSoftSkinVertex& V : S.SoftVertices)
		{
			MeshPos.Add(V.Position);
			MeshBox += V.Position;
		}
	}
	TArray<float> Dist;
	int32 First = 0;
	const int32 Step = FMath::Max(1, D.GetNumStrands() / 400);
	for (int32 s = 0; s < D.GetNumStrands(); ++s)
	{
		if (s % Step == 0)
		{
			const FVector3f R = Pos[FVertexID(First)];
			float Best = MAX_flt;
			for (const FVector3f& V : MeshPos)
			{
				Best = FMath::Min(Best, FVector3f::DistSquared(R, V));
			}
			Dist.Add(FMath::Sqrt(Best));
		}
		First += Count[FStrandID(s)];
	}
	// widths: per point, or (Blender's Alembic) one per strand, tapered by the groom's TipScale
	TVertexAttributesConstRef<float> W = D.VertexAttributes().GetAttributesRef<float>(HairAttribute::Vertex::Width);
	TStrandAttributesConstRef<float> SW = D.StrandAttributes().GetAttributesRef<float>(HairAttribute::Strand::Width);
	float WMax = 0.f;
	for (int32 i = 0; W.IsValid() && i < D.GetNumVertices(); ++i)
	{
		WMax = FMath::Max(WMax, W[FVertexID(i)]);
	}
	for (int32 i = 0; SW.IsValid() && i < D.GetNumStrands(); ++i)
	{
		WMax = FMath::Max(WMax, SW[FStrandID(i)]);
	}
	UE_LOG(LogCCGP, Display, TEXT("%s: widths %s, the widest %.4f mm"), *G->GetName(),
		W.IsValid() ? TEXT("per point") : SW.IsValid() ? TEXT("per strand") : TEXT("MISSING"), WMax * 10.f);
	Dist.Sort();
	const float Median = Dist.Num() ? Dist[Dist.Num() / 2] : -1.f;
	UE_LOG(LogCCGP, Display, TEXT("%s: %d strands, %d points; bounds %s - %s (mesh %s - %s); roots to the mesh: median %.2f cm, 95%% %.2f cm, max %.2f cm"),
		*G->GetName(), D.GetNumStrands(), D.GetNumVertices(), *Box.Min.ToString(), *Box.Max.ToString(), *MeshBox.Min.ToString(),
		*MeshBox.Max.ToString(), Median, Dist.Num() ? Dist[Dist.Num() * 95 / 100] : -1.f, Dist.Num() ? Dist.Last() : -1.f);
	return Median;
}

/** a mesh's triangles in a uniform grid (each in every cell its bounds touch), for the nearest triangle to a point */
struct FTriangleGrid
{
	const TArray<FVector3f>* P = nullptr;
	const TArray<uint32>* Idx = nullptr;
	float Cell = 2.f;
	TMap<FIntVector, TArray<int32>> Cells;

	FIntVector Key(const FVector3f& V) const
	{
		return FIntVector(FMath::FloorToInt(V.X / Cell), FMath::FloorToInt(V.Y / Cell), FMath::FloorToInt(V.Z / Cell));
	}

	/** the triangles with a vertex within Region */
	void Build(const TArray<FVector3f>& InP, const TArray<uint32>& InIdx, const FBox3f& Region)
	{
		P = &InP;
		Idx = &InIdx;
		for (int32 t = 0; t < InIdx.Num() / 3; ++t)
		{
			FBox3f B(ForceInit);
			for (int32 k = 0; k < 3; ++k)
			{
				B += InP[InIdx[3 * t + k]];
			}
			if (!B.Intersect(Region))
			{
				continue;
			}
			const FIntVector A = Key(B.Min), C = Key(B.Max);
			for (int32 x = A.X; x <= C.X; ++x)
			{
				for (int32 y = A.Y; y <= C.Y; ++y)
				{
					for (int32 z = A.Z; z <= C.Z; ++z)
					{
						Cells.FindOrAdd(FIntVector(x, y, z)).Add(t);
					}
				}
			}
		}
	}

	/** the nearest triangle (INDEX_NONE if none within 8 cells), its closest point */
	int32 Nearest(const FVector3f& Q, FVector3f& OutClosest) const
	{
		const FIntVector K = Key(Q);
		int32 Best = INDEX_NONE;
		float BestD = MAX_flt;
		for (int32 r = 0; r <= 8; ++r)
		{
			// a shell of cells at Chebyshev distance r; done once nothing nearer can be in the next shells
			if (Best != INDEX_NONE && BestD < FMath::Square((r - 1) * Cell))
			{
				break;
			}
			for (int32 x = -r; x <= r; ++x)
			{
				for (int32 y = -r; y <= r; ++y)
				{
					for (int32 z = -r; z <= r; ++z)
					{
						if (FMath::Max3(FMath::Abs(x), FMath::Abs(y), FMath::Abs(z)) != r)
						{
							continue;
						}
						const TArray<int32>* L = Cells.Find(K + FIntVector(x, y, z));
						for (int32 t : L ? *L : TArray<int32>())
						{
							const FVector C = FMath::ClosestPointOnTriangleToPoint(FVector(Q), FVector((*P)[(*Idx)[3 * t]]),
								FVector((*P)[(*Idx)[3 * t + 1]]), FVector((*P)[(*Idx)[3 * t + 2]]));
							const float D = float(FVector::DistSquared(C, FVector(Q)));
							if (D < BestD)
							{
								BestD = D;
								Best = t;
								OutClosest = FVector3f(C);
							}
						}
					}
				}
			}
		}
		return Best;
	}
};

/** UE's root frame on triangle t (HairStrandsBindingCommon.ush, GetHairMeshBasis): origin at the barycentric point,
 *  normal the interpolated vertex normals, tangent normal x (V2 - V0), V0..V2 in the index buffer's order */
struct FRootFrame
{
	FVector3f O, T, B, N;

	FRootFrame(const TArray<FVector3f>& P, const TArray<FVector3f>& Nrm, const TArray<uint32>& Idx, int32 t, const FVector3f& Bary)
	{
		const uint32 I0 = Idx[3 * t], I1 = Idx[3 * t + 1], I2 = Idx[3 * t + 2];
		O = P[I0] * Bary.X + P[I1] * Bary.Y + P[I2] * Bary.Z;
		N = (Nrm[I0] * Bary.X + Nrm[I1] * Bary.Y + Nrm[I2] * Bary.Z).GetSafeNormal();
		T = (N ^ (P[I2] - P[I0])).GetSafeNormal();
		B = (T ^ N).GetSafeNormal();
	}

	FVector3f ToLocal(const FVector3f& X) const
	{
		const FVector3f D = X - O;
		return FVector3f(D | T, D | B, D | N);
	}

	FVector3f ToWorld(const FVector3f& L) const
	{
		return O + T * L.X + B * L.Y + N * L.Z;
	}
};

FVector3f Barycentric(const FVector3f& Q, const TArray<FVector3f>& P, const TArray<uint32>& Idx, int32 t)
{
	return FVector3f(FMath::ComputeBaryCentric2D(FVector(Q), FVector(P[Idx[3 * t]]), FVector(P[Idx[3 * t + 1]]), FVector(P[Idx[3 * t + 2]])));
}

/** a mesh LOD of Base at rest (P0, N0) and at Body Sex 1 (P1: + Body_Sex + the joints' translations, skinned;
 *  N1: + Body_Sex's normal deltas; the joints only translate), its triangles in the index buffer's order */
struct FSexSurface
{
	TArray<FVector3f> P0, N0, P1, N1;
	const TArray<uint32>* Idx = nullptr;
	FTriangleGrid Grid0, Grid1;
	int32 LastUnbindTriangle = INDEX_NONE;

	void Build(const FSkeletalMeshLODModel& LOD, TArrayView<const FMorphTargetDelta> Deltas, const TArray<FVector3f>& Move, const FBox3f& Region)
	{
		for (const FSkelMeshSection& S : LOD.Sections)
		{
			for (const FSoftSkinVertex& V : S.SoftVertices)
			{
				FVector3f Skin = FVector3f::ZeroVector;
				for (int32 k = 0; k < MAX_TOTAL_INFLUENCES; ++k)
				{
					const float W = V.InfluenceWeights[k] / 65535.f;
					if (W > 0.f && S.BoneMap.IsValidIndex(V.InfluenceBones[k]))
					{
						Skin += Move[S.BoneMap[V.InfluenceBones[k]]] * W;
					}
				}
				P0.Add(V.Position);
				N0.Add(FVector3f(V.TangentZ));
				P1.Add(V.Position + Skin);
				N1.Add(FVector3f(V.TangentZ));
			}
		}
		for (const FMorphTargetDelta& D : Deltas)
		{
			if (P1.IsValidIndex(D.SourceIdx))
			{
				P1[D.SourceIdx] += D.PositionDelta;
				N1[D.SourceIdx] += D.TangentZDelta;
			}
		}
		for (FVector3f& N : N0)
		{
			N = N.GetSafeNormal();
		}
		for (FVector3f& N : N1)
		{
			N = N.GetSafeNormal();
		}
		Idx = &LOD.IndexBuffer;
		Grid0.Build(P0, *Idx, Region.ExpandBy(15.f));
		Grid1.Build(P1, *Idx, Region);
	}

	/** Out: the strand Fs (at Body Sex 1) turned from its root's frame there to the same frame at rest */
	bool Unbind(TArrayView<const FVector3f> Fs, TArrayView<FVector3f> Out)
	{
		FVector3f Closest;
		LastUnbindTriangle = Grid1.Nearest(Fs[0], Closest);
		if (LastUnbindTriangle == INDEX_NONE)
		{
			return false;
		}
		const FVector3f Bary = Barycentric(Closest, P1, *Idx, LastUnbindTriangle);
		const FRootFrame Ff(P1, N1, *Idx, LastUnbindTriangle, Bary), Fm(P0, N0, *Idx, LastUnbindTriangle, Bary);
		for (int32 k = 0; k < Fs.Num(); ++k)
		{
			Out[k] = Fm.ToWorld(Ff.ToLocal(Fs[k]));
		}
		return true;
	}

	/** how far UE puts the rest strand Xs at Body Sex 1 from Fs (the farthest point; bound to the rest shape's nearest
	 *  triangle, OutTriangle) */
	float Error(TArrayView<const FVector3f> Xs, TArrayView<const FVector3f> Fs, int32* OutTriangle = nullptr) const
	{
		FVector3f Closest;
		const int32 t = Grid0.Nearest(Xs[0], Closest);
		if (OutTriangle)
		{
			*OutTriangle = t;
		}
		if (t == INDEX_NONE)
		{
			return MAX_flt;
		}
		const FVector3f Bary = Barycentric(Closest, P0, *Idx, t);
		const FRootFrame Gm(P0, N0, *Idx, t, Bary), Gf(P1, N1, *Idx, t, Bary);
		float E = 0.f;
		for (int32 k = 0; k < Xs.Num(); ++k)
		{
			E = FMath::Max(E, FVector3f::Dist(Gf.ToWorld(Gm.ToLocal(Xs[k])), Fs[k]));
		}
		return E;
	}
};

/** The female Base groom: the file has the female hair as in Blender (Base at Body Sex 1: the Body_Sex morph and the
 *  joints moved to Female's); each strand is turned from its root's frame on that shape to the same frame on Base's
 *  rest shape, with UE's own data (LOD 0's triangles in the index buffer's order, its vertex normals, Body_Sex's
 *  position and normal deltas, the joints' offsets from SKM_CCGP_Female's skeleton). UE's binding turns it back with
 *  the frame as the morph and the joints move, so the female hair comes back exactly. A root UE would bind to another
 *  triangle (on an edge) keeps its strand if that turns back within 1 cm, else the strand is collapsed onto its root. */
bool UnbindFemaleGroom(UGroomAsset* G, USkeletalMesh* Base, USkeletalMesh* Female, bool& bOutNeedsLOD0)
{
	UMorphTarget* Morph = Base->FindMorphTarget(TEXT("Body_Sex"));
	if (!Morph || !Female)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: needs %s's Body_Sex morph target and SKM_CCGP_Female"), *G->GetName(), *Base->GetName());
		return false;
	}
	const FReferenceSkeleton& RB = Base->GetRefSkeleton();
	const FReferenceSkeleton& RF = Female->GetRefSkeleton();
	const TArray<FTransform> CB = ComponentSpace(RB);
	const TArray<FTransform> CF = ComponentSpace(RF);
	TArray<FVector3f> Move;
	Move.SetNum(RB.GetNum());
	for (int32 i = 0; i < RB.GetNum(); ++i)
	{
		const int32 j = RF.FindBoneIndex(RB.GetBoneName(i));
		Move[i] = j == INDEX_NONE ? FVector3f::ZeroVector : FVector3f(CF[j].GetLocation() - CB[i].GetLocation());
	}
	FHairDescription D = G->GetHairDescription();
	TVertexAttributesRef<FVector3f> Pos = D.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
	TStrandAttributesConstRef<int32> Count = D.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::VertexCount);
	FBox3f Roots(ForceInit);
	TArray<FVector3f> F;
	TArray<int32> Firsts;
	for (int32 c = 0, First = 0; c < D.GetNumStrands(); First += Count[FStrandID(c)], ++c)
	{
		Roots += Pos[FVertexID(First)];
		Firsts.Add(First);
	}
	Firsts.Add(D.GetNumVertices());
	for (int32 v = 0; v < D.GetNumVertices(); ++v)
	{
		F.Add(Pos[FVertexID(v)]);
	}
	const FBox3f Region = Roots.ExpandBy(5.f);
	const int32 NumLODs = Base->GetImportedModel()->LODModels.Num();
	TArray<FSexSurface> Surf;
	Surf.SetNum(NumLODs);
	for (int32 L = 0; L < NumLODs; ++L)
	{
		Surf[L].Build(Base->GetImportedModel()->LODModels[L], Morph->GetMorphTargetDeltas(L), Move, Region);
	}
	// LOD 0: each strand into the rest shape; a root UE binds to another triangle (on an edge) keeps its strand if
	// that turns back within 1 cm, else the strand is collapsed onto its root
	int32 Collapsed = 0, Rebound = 0;
	float MaxMove = 0.f;
	TArray<FVector3f> X;
	X.SetNumUninitialized(F.Num());
	for (int32 c = 0; c < Firsts.Num() - 1; ++c)
	{
		const int32 First = Firsts[c], N = Firsts[c + 1] - First;
		const TArrayView<const FVector3f> Fs(F.GetData() + First, N);
		const TArrayView<FVector3f> Xs(X.GetData() + First, N);
		if (!Surf[0].Unbind(Fs, Xs))
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: a strand has no triangle near its root on %s"), *G->GetName(), *Base->GetName());
			return false;
		}
		int32 t = INDEX_NONE;
		const float Dev = Surf[0].Error(Xs, Fs, &t);
		Rebound += t != Surf[0].LastUnbindTriangle ? 1 : 0;
		if (Dev >= 1.f)
		{
			++Collapsed;
			for (int32 k = 1; k < N; ++k)
			{
				Xs[k] = Xs[0];
			}
		}
		for (int32 k = 0; k < N; ++k)
		{
			MaxMove = FMath::Max(MaxMove, FVector3f::Dist(Xs[k], Fs[k]));
			Pos[FVertexID(First + k)] = Xs[k];
		}
	}
	// how far UE puts the hair at each LOD (its own triangles; strands collapsed above left out); over 5 cm at a
	// reduced LOD: the groom needs the mesh at LOD 0 (FCCGPHairMesh::FemaleNeedsLOD0)
	bOutNeedsLOD0 = false;
	for (int32 L = 0; L < NumLODs; ++L)
	{
		TArray<float> E;
		for (int32 c = 0; c < Firsts.Num() - 1; ++c)
		{
			const int32 First = Firsts[c], N = Firsts[c + 1] - First;
			if (X[First + 1] != X[First])
			{
				E.Add(Surf[L].Error(TArrayView<const FVector3f>(X.GetData() + First, N), TArrayView<const FVector3f>(F.GetData() + First, N)));
			}
		}
		E.Sort();
		const int32 Over = E.Num() - Algo::LowerBound(E, 5.f);
		UE_LOG(LogCCGP, Display, TEXT("%s at mesh LOD %d: strands off by median %.2f, 95%% %.2f, max %.1f cm; %d over 5 cm"), *G->GetName(), L,
			E[E.Num() / 2], E[E.Num() * 95 / 100], E.Last(), Over);
		bOutNeedsLOD0 |= L > 0 && Over > 0;
	}
	G->Modify();
	G->CommitHairDescription(MoveTemp(D), EHairDescriptionType::Source);
	UE_LOG(LogCCGP, Display, TEXT("%s: %d strands turned into %s's rest shape with UE's root frames (points moved up to %.1f cm; %d roots bound to another triangle there, %d of them collapsed)%s"),
		*G->GetName(), Firsts.Num() - 1, *Base->GetName(), MaxMove, Rebound, Collapsed, bOutNeedsLOD0 ? TEXT("; needs the mesh at LOD 0") : TEXT(""));
	return true;
}

/** the groom's deformer attributes (its dataflow rest collection, read by DG_CCGP_HairSex / DG_CCGP_HairTrim):
 *  - CurveLengths (group StrandsCurves, per strand): x its length, y its length as the female hair (Body Sex 1), z its
 *    cut factor (Hair Length x z: random in LenCutRand..1, as Blender's Trim), cm;
 *  - with SexFile (<Mesh>_<style>_sex.bin, scripts/export_grooms.py): SexOffset (group StrandsPoints, per point: xyz
 *    the offset to the female hair, cm, UE space; w its visibility, see the file).
 *  False if the file does not match the groom. */
bool ApplyHairAttributes(UGroomAsset* G, const FString& SexFile, const FVector& Rotation, const FVector& Scale, float LenCutRand)
{
	const FHairDescription D = G->GetHairDescription();
	TVertexAttributesConstRef<FVector3f> Pos = D.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
	TStrandAttributesConstRef<int32> Count = D.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::VertexCount);
	const int32 NumCurves = D.GetNumStrands();
	const int32 NumPoints = D.GetNumVertices();
	TArray<FVector3f> Offsets;
	TArray<float> Visible;
	if (!SexFile.IsEmpty())
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *SexFile) || Bytes.Num() < 16 + 36 || FMemory::Memcmp(Bytes.GetData(), "CCGPSEX1", 8) != 0)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: not a CCGP sex offsets file"), *SexFile);
			return false;
		}
		uint32 FileCurves = 0, PerCurve = 0;
		FMemory::Memcpy(&FileCurves, Bytes.GetData() + 8, 4);
		FMemory::Memcpy(&PerCurve, Bytes.GetData() + 12, 4);
		const float* Check = reinterpret_cast<const float*>(Bytes.GetData() + 16);
		const float* Values = Check + 9;
		const int64 FilePoints = int64(FileCurves) * PerCurve;
		if (Bytes.Num() != 16 + 36 + FilePoints * 16 || NumCurves != int32(FileCurves) || NumPoints != FilePoints)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: %u curves x %u points, the groom %d strands, %d points"), *SexFile, FileCurves, PerCurve,
				NumCurves, NumPoints);
			return false;
		}
		// the import's conversion (AlembicHairTranslator: scale, then rotation), checked on three roots
		const FMatrix Conv = FScaleMatrix::Make(Scale) * FRotationMatrix::Make(FQuat::MakeFromEuler(Rotation));
		const int64 Roots[3] = {0, int64(FileCurves / 2) * PerCurve, int64(FileCurves - 1) * PerCurve};
		float Worst = 0.f;
		for (int32 k = 0; k < 3; ++k)
		{
			const FVector P = Conv.TransformPosition(FVector(Check[3 * k], Check[3 * k + 1], Check[3 * k + 2]));
			Worst = FMath::Max(Worst, float(FVector::Dist(P, FVector(Pos[FVertexID(int32(Roots[k]))]))));
		}
		if (Worst > 0.05f)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: the points do not match the groom's (%.3f cm off)"), *SexFile, Worst);
			return false;
		}
		Offsets.SetNumUninitialized(NumPoints);
		Visible.SetNumUninitialized(NumPoints);
		for (int32 i = 0; i < NumPoints; ++i)
		{
			const float* V = Values + 4 * int64(i);
			Offsets[i] = FVector3f(FVector(Conv.TransformVector(FVector(V[0], V[1], V[2]))));
			Visible[i] = V[3];
		}
	}
	FManagedArrayCollection* Coll = new FManagedArrayCollection();
	const FName Curves(TEXT("StrandsCurves")), Points(TEXT("StrandsPoints"));
	Coll->AddGroup(Curves);
	Coll->AddElements(NumCurves, Curves);
	TManagedArray<FVector4f>& Len = Coll->AddAttribute<FVector4f>(TEXT("CurveLengths"), Curves);
	FRandomStream Rand(17);
	float MaxLen = 0.f, MaxOff = 0.f;
	int32 First = 0, Fade = 0;
	for (int32 c = 0; c < NumCurves; ++c)
	{
		const int32 N = Count[FStrandID(c)];
		float L = 0.f, Lf = 0.f;
		for (int32 k = First + 1; k < First + N; ++k)
		{
			const FVector3f A = Pos[FVertexID(k - 1)], B = Pos[FVertexID(k)];
			L += FVector3f::Dist(A, B);
			Lf += Offsets.Num() ? FVector3f::Dist(A + Offsets[k - 1], B + Offsets[k]) : FVector3f::Dist(A, B);
		}
		Len[c] = FVector4f(L, Lf, Rand.FRandRange(LenCutRand, 1.f), 0.f);
		MaxLen = FMath::Max3(MaxLen, L, Lf);
		Fade += Visible.Num() && Visible[First] != 0.f ? 1 : 0;
		First += N;
	}
	if (First != NumPoints)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s: its strands' point counts do not add up (%d of %d)"), *G->GetName(), First, NumPoints);
		return false;
	}
	if (Offsets.Num())
	{
		Coll->AddGroup(Points);
		Coll->AddElements(NumPoints, Points);
		TManagedArray<FVector4f>& A = Coll->AddAttribute<FVector4f>(TEXT("SexOffset"), Points);
		for (int32 i = 0; i < NumPoints; ++i)
		{
			A[i] = FVector4f(Offsets[i], Visible[i]);
			MaxOff = FMath::Max(MaxOff, Offsets[i].Size());
		}
	}
	G->Modify();
	G->GetDataflowSettings().SetRestCollection(Coll);
	G->MarkPackageDirty();
	UE_LOG(LogCCGP, Display, TEXT("%s: strand lengths up to %.1f cm%s"), *G->GetName(), MaxLen, Offsets.Num()
		? *FString::Printf(TEXT("; Body Sex offsets for every point (the largest %.1f cm; %d strands fade in or out)"), MaxOff, Fade) : TEXT(""));
	return true;
}

UObject* DataInterfaceOf(UOptimusNode* Node)
{
	const FObjectProperty* P = FindFProperty<FObjectProperty>(Node->GetClass(), TEXT("DataInterfaceData"));
	return P ? P->GetObjectPropertyValue_InContainer(Node) : nullptr;
}

UOptimusNodePin* PinNamed(UOptimusNode* Node, FName Name)
{
	for (EOptimusNodePinDirection Dir : {EOptimusNodePinDirection::Input, EOptimusNodePinDirection::Output})
	{
		for (UOptimusNodePin* P : Node->GetPinsByDirection(Dir, true))
		{
			if (P->GetFName() == Name)
			{
				return P;
			}
		}
	}
	return nullptr;
}

/** a Groom Attribute node (Name, a float4 per Domain element: ControlPoint / Curve) fed by the groom source; its value pin */
UOptimusNodePin* AddAttributeNode(UOptimusNodeGraph* Graph, UOptimusNodePin* GroomSource, const TCHAR* Name, const TCHAR* Domain, const FVector2D& At)
{
	UClass* AttrClass = FindObject<UClass>(nullptr, TEXT("/Script/HairStrandsDeformer.OptimusGroomAttributeReadDataInterface"));
	UOptimusNode* Attr = AttrClass ? Graph->AddDataInterfaceNode(AttrClass, At) : nullptr;
	UObject* DI = Attr ? DataInterfaceOf(Attr) : nullptr;
	auto SetEnum = [DI](const TCHAR* Prop, const TCHAR* Value)
	{
		const FEnumProperty* EP = FindFProperty<FEnumProperty>(DI->GetClass(), Prop);
		const int64 V = EP ? EP->GetEnum()->GetValueByNameString(Value) : INDEX_NONE;
		if (V != INDEX_NONE)
		{
			EP->GetUnderlyingProperty()->SetIntPropertyValue(EP->ContainerPtrToValuePtr<void>(DI), V);
		}
		return V != INDEX_NONE;
	};
	const FNameProperty* NameProp = DI ? FindFProperty<FNameProperty>(DI->GetClass(), TEXT("GroomAttributeName")) : nullptr;
	if (!NameProp || !SetEnum(TEXT("GroomAttributeGroup"), Domain) || !SetEnum(TEXT("GroomAttributeType"), TEXT("Vector4")))
	{
		UE_LOG(LogCCGP, Error, TEXT("could not add a Groom Attribute node (%s)"), Name);
		return nullptr;
	}
	NameProp->SetPropertyValue_InContainer(DI, FName(Name));
	Attr->RecreatePinsFromPinDefinitions();
	UOptimusNodePin* Value = PinNamed(Attr, TEXT("ValueTypedData"));
	UOptimusNodePin* Groom = PinNamed(Attr, GroomSource->GetFName());
	if (!Value || !Groom || !Graph->AddLink(GroomSource, Groom))
	{
		UE_LOG(LogCCGP, Error, TEXT("Groom Attribute node %s: its pins missing / not linked"), Name);
		return nullptr;
	}
	return Value;
}

/** /Game/CCGP/Hair/DG_CCGP_HairSex (bSex) or DG_CCGP_HairTrim: UE's strands binding deformer (DG_StrandsBinding: each
 *  strand turned with its root triangle) with, before that, in rest space:
 *  - bSex: each point + BodySex (variable, 0-1) x its SexOffset (the male hair blends into the female hair, as
 *    Blender's groom; strands not shown at this Body Sex collapse onto their root);
 *  - each strand cut at HairLength (variable, cm) x its cut factor, as Blender's Trim (the points beyond it gathered
 *    at the cut; strands cut below 0.5 cm collapse onto their root); a strand longer than 60 cm x its factor (Blender
 *    keeps it whole at 60) has its cut scaled up by as much, so that 60 is the hair as imported.
 *  The points of each strand are evenly spaced (scripts/export_grooms.py), so the cut is a fraction of the points. */
UOptimusDeformer* BuildHairDeformer(bool bSex, TArray<UPackage*>& Packages)
{
	UOptimusDeformer* Src = LoadObject<UOptimusDeformer>(nullptr, TEXT("/HairStrands/Deformers/DG_StrandsBinding.DG_StrandsBinding"));
	if (!Src)
	{
		UE_LOG(LogCCGP, Error, TEXT("no DG_StrandsBinding (HairStrands, DeformerGraph plugins)"));
		return nullptr;
	}
	const FString Name = bSex ? TEXT("DG_CCGP_HairSex") : TEXT("DG_CCGP_HairTrim");
	const FString Path = FString(HairPath) / Name;
	if (UOptimusDeformer* Old = LoadObject<UOptimusDeformer>(nullptr, *(Path + TEXT(".") + Name), nullptr, LOAD_NoWarn | LOAD_Quiet))
	{
		Old->ClearFlags(RF_Public | RF_Standalone);
		Old->Rename(nullptr, GetTransientPackage(), REN_DontCreateRedirectors | REN_NonTransactional);
	}
	UPackage* Pkg = CreatePackage(*Path);
	UOptimusDeformer* D = DuplicateObject<UOptimusDeformer>(Src, Pkg, *Name);
	D->SetFlags(RF_Public | RF_Standalone);
	FAssetRegistryModule::AssetCreated(D);
	UOptimusNodeGraph* Graph = D->GetUpdateGraph();
	UOptimusNode* Kernel = nullptr;
	UOptimusNode* Read = nullptr;
	for (UOptimusNode* N : Graph->GetAllNodes())
	{
		if (N->GetClass()->GetName() == TEXT("OptimusNode_CustomComputeKernel"))
		{
			Kernel = N;
		}
		else if (UObject* DI = DataInterfaceOf(N))
		{
			if (DI->GetClass()->GetName() == TEXT("OptimusGroomStrandsReadDataInterface"))
			{
				Read = N;
			}
		}
	}
	UOptimusNodePin* ReadGroom = Read ? PinNamed(Read, TEXT("Groom Asset")) : nullptr;
	TArray<UOptimusNodePin*> Sources = ReadGroom ? Graph->GetConnectedPins(ReadGroom) : TArray<UOptimusNodePin*>();
	if (!Kernel || !Read || Sources.Num() != 1)
	{
		UE_LOG(LogCCGP, Error, TEXT("DG_StrandsBinding: not the expected graph (kernel, Read Groom Strands and its groom source)"));
		return nullptr;
	}
	const FVector2D At = Read->GetGraphPosition();
	// the variables (double: Optimus's variable type for floats) and their get nodes
	auto AddVariable = [D, Graph](const TCHAR* VarName, const FVector2D& Pos, double Default) -> UOptimusNodePin*
	{
		const FOptimusDataTypeRef Type(FOptimusDataTypeRegistry::Get().FindType(*FDoubleProperty::StaticClass()));
		UOptimusVariableDescription* Var = D->AddVariable(Type, VarName);
		if (!Var)
		{
			return nullptr;
		}
		Var->DefaultValueStruct.SetValue(Type, TArrayView<const uint8>(reinterpret_cast<const uint8*>(&Default), sizeof(double)));
		UOptimusNode* Get = Graph->AddVariableGetNode(Var, Pos);
		TArray<UOptimusNodePin*> Out = Get ? Get->GetPinsByDirection(EOptimusNodePinDirection::Output, false) : TArray<UOptimusNodePin*>();
		return Out.Num() ? Out[0] : nullptr;
	};
	TArray<TPair<FName, UOptimusNodePin*>> Added = {
		{TEXT("CurveOffsetPoint"), PinNamed(Read, TEXT("CurveOffsetPoint"))},
		{TEXT("CurveNumPoint"), PinNamed(Read, TEXT("CurveNumPoint"))},
		{TEXT("CurveLengths"), AddAttributeNode(Graph, Sources[0], TEXT("CurveLengths"), TEXT("Curve"), At + FVector2D(0.0, 700.0))},
		{TEXT("HairLength"), AddVariable(TEXT("HairLength"), At + FVector2D(0.0, -200.0), 60.0)},
	};
	if (bSex)
	{
		Added.Add({TEXT("SexOffset"), AddAttributeNode(Graph, Sources[0], TEXT("SexOffset"), TEXT("ControlPoint"), At + FVector2D(0.0, 900.0))});
		Added.Add({TEXT("BodySex"), AddVariable(TEXT("BodySex"), At + FVector2D(0.0, -350.0), 0.0)});
	}
	for (const TPair<FName, UOptimusNodePin*>& A : Added)
	{
		if (!A.Value)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: no %s"), *Name, *A.Key.ToString());
			return nullptr;
		}
	}
	// the kernel's inputs: its own and the added ones (pins recreated as the editor's paste does, then linked)
	FStructProperty* InProp = FindFProperty<FStructProperty>(Kernel->GetClass(), TEXT("InputBindingArray"));
	FOptimusParameterBindingArray* Bindings = InProp->ContainerPtrToValuePtr<FOptimusParameterBindingArray>(Kernel);
	TArray<TPair<FName, UOptimusNodePin*>> Inputs;
	for (const FOptimusParameterBinding& B : Bindings->InnerArray)
	{
		UOptimusNodePin* KP = PinNamed(Kernel, B.Name.Name);
		TArray<UOptimusNodePin*> From = KP ? Graph->GetConnectedPins(KP) : TArray<UOptimusNodePin*>();
		Inputs.Add({B.Name.Name, From.Num() ? From[0] : nullptr});
	}
	for (const TPair<FName, UOptimusNodePin*>& A : Added)
	{
		FOptimusParameterBinding B;
		B.Name.Name = A.Key;
		B.DataType = FOptimusDataTypeRef(A.Value->GetDataType());
		B.DataDomain = A.Value->GetDataDomain();
		Bindings->InnerArray.Add(B);
		Inputs.Add(A);
	}
	FPropertyChangedEvent Changed(FindFProperty<FArrayProperty>(FOptimusParameterBindingArray::StaticStruct(), TEXT("InnerArray")), EPropertyChangeType::ValueSet);
	Changed.SetActiveMemberProperty(InProp);
	Kernel->PostEditChangeProperty(Changed);
	for (const TPair<FName, UOptimusNodePin*>& In : Inputs)
	{
		UOptimusNodePin* KP = PinNamed(Kernel, In.Key);
		if (!In.Value || !KP || !Graph->AddLink(In.Value, KP))
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: could not link the kernel's %s"), *Name, *In.Key.ToString());
			return nullptr;
		}
	}
	FStructProperty* SrcProp = FindFProperty<FStructProperty>(Kernel->GetClass(), TEXT("ShaderSource"));
	FOptimusShaderText* Text = SrcProp->ContainerPtrToValuePtr<FOptimusShaderText>(Kernel);
	Text->ShaderText = FString(bSex
		? TEXT("#define CCGP_SEX 1\n")
		: TEXT("#define CCGP_SEX 0\n")) + TEXT(
		"// CCGP: Body Sex (CCGP_SEX: the point moved towards the female hair, rest space; strands not shown at this Body\n"
		"// Sex collapse onto their root: SexOffset.w < 0 shown while BodySex < -w, > 0 while BodySex > w) and Hair Length\n"
		"// (each strand cut at HairLength x its cut factor; its points are evenly spaced)\n"
		"float3 CCGPPoint(uint P, float S)\n"
		"{\n"
		"#if CCGP_SEX\n"
		"    return ReadPointRestPosition(P) + S * ReadSexOffset(P).xyz;\n"
		"#else\n"
		"    return ReadPointRestPosition(P);\n"
		"#endif\n"
		"}\n"
		"\n"
		"KERNEL\n"
		"{\n"
		"    if (Index >= (uint)ReadNumThreads().x) return;\n"
		"    const uint ObjectPoint = Index;\n"
		"    const uint ObjectCurve = ReadPointCurveIndex(ObjectPoint);\n"
		"    const uint First = ReadCurveOffsetPoint(ObjectCurve);\n"
		"    const uint Num = max(ReadCurveNumPoint(ObjectCurve), 2u);\n"
		"    const float4 Len = ReadCurveLengths(ObjectCurve);\n"
		"#if CCGP_SEX\n"
		"    const float S = saturate(ReadBodySex());\n"
		"    const float W = ReadSexOffset(ObjectPoint).w;\n"
		"    bool bShown = W == 0 || (W < 0 ? S < -W : S > W);\n"
		"    const float Full = lerp(Len.x, Len.y, S);\n"
		"#else\n"
		"    const float S = 0;\n"
		"    bool bShown = true;\n"
		"    const float Full = Len.x;\n"
		"#endif\n"
		"    // Blender's Trim leaves a strand longer than 60 cm x its factor whole at Hair Length 60: so does this (the\n"
		"    // cut scaled up for such a strand), so that 60 is the hair as imported\n"
		"    const float Cut = ReadHairLength() * Len.z * max(1.0, Full / (60.0 * Len.z));\n"
		"    bShown = bShown && Cut >= 0.5;\n"
		"    float3 Rest;\n"
		"    if (!bShown)\n"
		"    {\n"
		"        Rest = ReadPointRestPosition(First);\n"
		"    }\n"
		"    else\n"
		"    {\n"
		"        const float T = saturate(Cut / max(Full, 1e-4)) * (Num - 1);\n"
		"        const float K = (float)(ObjectPoint - First);\n"
		"        if (K <= T)\n"
		"        {\n"
		"            Rest = CCGPPoint(ObjectPoint, S);\n"
		"        }\n"
		"        else\n"
		"        {\n"
		"            const uint J = min((uint)T, Num - 2);\n"
		"            Rest = lerp(CCGPPoint(First + J, S), CCGPPoint(First + J + 1, S), saturate(T - J));\n"
		"        }\n"
		"    }\n"
		"    WritePointDeformedPosition(ObjectPoint, ComputeRigidPosition(Rest,\n"
		"        ReadCurveRestTransform(ObjectCurve), ReadCurveDeformedTransform(ObjectCurve)));\n"
		"}\n");
	FPropertyChangedEvent TextChanged(SrcProp, EPropertyChangeType::ValueSet);
	Kernel->PostEditChangeProperty(TextChanged);
	TArray<FString> Messages;
	FDelegateHandle H = D->GetCompileMessageDelegate().AddLambda([&Messages](const FOptimusCompilerDiagnostic& Diag)
	{
		Messages.Add(Diag.Message.ToString());
	});
	bool bCompiled = D->Compile();
	// the kernel's shaders compile in the background: wait, so that their errors are reported here
	if (GShaderCompilingManager)
	{
		GShaderCompilingManager->FinishAllCompilation();
	}
	D->GetCompileMessageDelegate().Remove(H);
	for (const FString& M : Messages)
	{
		const bool bError = M.Contains(TEXT("error"), ESearchCase::IgnoreCase);
		bCompiled &= !bError;
		if (bError)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s: %s"), *Name, *M);
		}
		else
		{
			UE_LOG(LogCCGP, Display, TEXT("%s: %s"), *Name, *M);
		}
	}
	if (!bCompiled)
	{
		UE_LOG(LogCCGP, Error, TEXT("%s did not compile"), *Name);
		return nullptr;
	}
	D->MarkPackageDirty();
	Packages.Add(Pkg);
	UE_LOG(LogCCGP, Display, TEXT("%s: compiled (%s)"), *Name, bSex ? TEXT("BodySex, HairLength") : TEXT("HairLength"));
	return D;
}

/** the grooms: output/grooms/<Mesh>_<style>.abc -> GA_CCGP_<Mesh>_<style> with M_CCGP_HairStrands, bound to the mesh
 *  (GB_CCGP_<Mesh>_<style>), and for a mesh with Body Sex offsets <Mesh>_<style>_female.abc -> GA_CCGP_<Mesh>_<style>_Female
 *  (GB_..._Female); Out: per mesh the grooms and bindings in the styles' order (DA_CCGP_Hair: the female ones too) */
bool SetupGrooms(const FString& Dir, const TMap<FString, USkeletalMesh*>& Meshes, const FVector& Rotation, const FVector& Scale,
	TArray<UPackage*>& Packages, TMap<FString, TArray<UGroomAsset*>>& OutGrooms, TMap<FString, TArray<UGroomBindingAsset*>>& OutBindings)
{
	FHairColors HC;
	if (!LoadHairColors(Dir / TEXT("hair_colors.json"), HC))
	{
		UE_LOG(LogCCGP, Error, TEXT("missing or unreadable %s (run scripts/export_grooms.py)"), *(Dir / TEXT("hair_colors.json")));
		return false;
	}
	// the runtime's menus (CCGPFunctionLibrary.h) must match the files' styles and presets, in order
	auto Matches = [](const UEnum* E, const TArray<FString>& Names, int32 First)
	{
		bool bOk = E->NumEnums() - 1 == First + Names.Num();
		for (int32 i = 0; bOk && i < Names.Num(); ++i)
		{
			bOk = E->GetDisplayNameTextByIndex(First + i).ToString() == Names[i];
		}
		if (!bOk)
		{
			UE_LOG(LogCCGP, Error, TEXT("%s does not match hair_colors.json (%s): update CCGPFunctionLibrary.h"), *E->GetName(), *FString::Join(Names, TEXT(", ")));
		}
		return bOk;
	};
	if (!Matches(StaticEnum<ECCGPHairStyle>(), HC.StyleNames, 0) || !Matches(StaticEnum<ECCGPHairColor>(), HC.PresetNames, 1)
		|| !Matches(StaticEnum<ECCGPLockColor>(), HC.PresetNames, 0))
	{
		return false;
	}
	UMaterial* Mat = HairStrandsMaterial(HC);
	if (!Mat)
	{
		return false;
	}
	Packages.Add(Mat->GetPackage());
	TMap<FString, int32> SexStyles;
	TMap<bool, UOptimusDeformer*> Deformers;
	TMap<FString, TArray<UGroomAsset*>> FemaleGrooms;
	TMap<FString, TArray<UGroomBindingAsset*>> FemaleBindings;
	TMap<FString, TArray<bool>> FemaleNeedsLOD0;
	for (const FString& MeshKey : HC.Meshes)
	{
		USkeletalMesh* Mesh = Meshes.FindRef(MeshKey);
		if (!Mesh)
		{
			continue;
		}
		// a groom (GA_CCGP_<Name>) from File with the hair material, its attributes (SexFile: its Body Sex offsets, or
		// none), bound to the mesh (GB_CCGP_<Name>); bFemale: File has the female hair, turned into the rest shape
		// (UnbindFemaleGroom; bNeedsLOD0: it needs the mesh at LOD 0); false on error
		auto Groom = [&](const FString& File, const FString& Suffix, const FString& SexFile, bool bFemale, UGroomAsset*& G, UGroomBindingAsset*& B,
			bool& bNeedsLOD0)
		{
			const FString Name = TEXT("GA_CCGP_") + Suffix;
			G = ImportGroom(File, Name, Rotation, Scale);
			bNeedsLOD0 = false;
			if (!G || (bFemale && !UnbindFemaleGroom(G, Mesh, Meshes.FindRef(TEXT("Female")), bNeedsLOD0)))
			{
				return false;
			}
			G->Modify();
			TArray<FHairGroupsMaterial> Mats;
			FHairGroupsMaterial& HM = Mats.AddDefaulted_GetRef();
			HM.Material = Mat;
			HM.SlotName = TEXT("Hair");
			G->SetHairGroupsMaterials(Mats);
			TArray<FHairGroupsRendering> Rendering = G->GetHairGroupsRendering();
			for (FHairGroupsRendering& R : Rendering)
			{
				R.MaterialSlotName = TEXT("Hair");
				// the file has one width per strand (the root's): tapered to the tip as in Blender
				R.GeometrySettings.HairRootScale = 1.f;
				R.GeometrySettings.HairTipScale = HC.TipScale;
			}
			G->SetHairGroupsRendering(Rendering);
			// with -HairDeformer: deformation enabled, as UE wants for a groom deformer (Physics > Solver Settings >
			// Enable Deformation; the groom component's Mesh Deformer is greyed out without it)
			for (FHairGroupsPhysics& Ph : G->GetHairGroupsPhysics())
			{
				Ph.SolverSettings.bEnableDeformation = GHairDeformer;
			}
			G->PostEditChange();
			FAssetCompilingManager::Get().FinishAllCompilation();
			CheckGroom(G, Mesh);
			// the deformer's attributes: the strands' lengths (Hair Length), the Body Sex offsets
			if (!ApplyHairAttributes(G, SexFile, Rotation, Scale, HC.LenCutRand))
			{
				return false;
			}
			const FString BName = TEXT("GB_CCGP_") + Suffix;
			B = LoadObject<UGroomBindingAsset>(nullptr, *FString::Printf(TEXT("%s/%s.%s"), HairPath, *BName, *BName), nullptr, LOAD_NoWarn | LOAD_Quiet);
			if (!B)
			{
				B = FHairStrandsCore::CreateGroomBindingAsset(EGroomBindingMeshType::SkeletalMesh, FString(HairPath) / BName, nullptr, G, nullptr, Mesh, 100, 0);
			}
			if (!B)
			{
				UE_LOG(LogCCGP, Error, TEXT("could not create %s"), *BName);
				return false;
			}
			B->Modify();
			B->SetGroom(G);
			B->SetSourceSkeletalMesh(nullptr);
			B->SetTargetSkeletalMesh(Mesh);
			B->Build();
			FGroomBindingCompilingManager::Get().FinishCompilation({B});
			UE_LOG(LogCCGP, Display, TEXT("%s: %s -> %s %s"), *B->GetName(), *G->GetName(), *Mesh->GetName(), B->IsValid() ? TEXT("built") : TEXT("INVALID"));
			if (!B->IsValid())
			{
				return false;
			}
			Packages.Append({G->GetPackage(), B->GetPackage()});
			return true;
		};
		for (const FString& Style : HC.Styles)
		{
			const FString File = Dir / FString::Printf(TEXT("%s_%s.abc"), *MeshKey, *Style);
			if (!FPaths::FileExists(File))
			{
				UE_LOG(LogCCGP, Error, TEXT("missing %s (run scripts/export_grooms.py)"), *File);
				return false;
			}
			// Base: <Mesh>_<style>_sex.bin, the Body Sex offsets
			const FString SexFile = Dir / FString::Printf(TEXT("%s_%s_sex.bin"), *MeshKey, *Style);
			const bool bSex = FPaths::FileExists(SexFile);
			UGroomAsset* G = nullptr;
			bool bNeedsLOD0 = false;
			UGroomBindingAsset* B = nullptr;
			if (!Groom(File, FString::Printf(TEXT("%s_%s"), *MeshKey, *Style), bSex ? SexFile : FString(), false, G, B, bNeedsLOD0))
			{
				return false;
			}
			SexStyles.FindOrAdd(MeshKey) += bSex ? 1 : 0;
			OutGrooms.FindOrAdd(MeshKey).Add(G);
			OutBindings.FindOrAdd(MeshKey).Add(B);
			// with the Body Sex offsets: <Mesh>_<style>_female.abc, the female hair (Base at Body Sex 1; CCGP Set Hair
			// from Body Sex 0.5, without the deformer)
			if (bSex)
			{
				const FString FemaleFile = Dir / FString::Printf(TEXT("%s_%s_female.abc"), *MeshKey, *Style);
				if (!FPaths::FileExists(FemaleFile))
				{
					UE_LOG(LogCCGP, Error, TEXT("missing %s (run scripts/export_grooms.py)"), *FemaleFile);
					return false;
				}
				if (!Groom(FemaleFile, FString::Printf(TEXT("%s_%s_Female"), *MeshKey, *Style), FString(), true, G, B, bNeedsLOD0))
				{
					return false;
				}
				FemaleGrooms.FindOrAdd(MeshKey).Add(G);
				FemaleBindings.FindOrAdd(MeshKey).Add(B);
				FemaleNeedsLOD0.FindOrAdd(MeshKey).Add(bNeedsLOD0);
			}
		}
	}
	// DA_CCGP_Hair: per mesh its grooms and bindings (CCGP Set Hair; the character blueprint, CCGPCharacter)
	const FString SetName = TEXT("DA_CCGP_Hair");
	UCCGPHairSet* Set = LoadObject<UCCGPHairSet>(nullptr, *FString::Printf(TEXT("%s/%s.%s"), HairPath, *SetName, *SetName), nullptr, LOAD_NoWarn | LOAD_Quiet);
	if (!Set)
	{
		Set = NewObject<UCCGPHairSet>(CreatePackage(*(FString(HairPath) / SetName)), *SetName, RF_Public | RF_Standalone);
		FAssetRegistryModule::AssetCreated(Set);
	}
	Set->Modify();
	Set->Meshes.Reset();
	for (const FString& MeshKey : HC.Meshes)
	{
		if (OutGrooms.Contains(MeshKey))
		{
			FCCGPHairMesh& E = Set->Meshes.AddDefaulted_GetRef();
			E.Mesh = Meshes.FindRef(MeshKey);
			E.Grooms = TArray<TObjectPtr<UGroomAsset>>(OutGrooms[MeshKey]);
			E.Bindings = TArray<TObjectPtr<UGroomBindingAsset>>(OutBindings[MeshKey]);
			if (FemaleGrooms.Contains(MeshKey))
			{
				E.FemaleGrooms = TArray<TObjectPtr<UGroomAsset>>(FemaleGrooms[MeshKey]);
				E.FemaleBindings = TArray<TObjectPtr<UGroomBindingAsset>>(FemaleBindings[MeshKey]);
				E.FemaleNeedsLOD0 = FemaleNeedsLOD0[MeshKey];
			}
			// the deformer (-HairDeformer only, experimental: in UE 5.8's editor it does not run until the groom's
			// resources are rebuilt, then it places the strands off the head): Body Sex and Hair Length when every
			// style has its Body Sex offsets, else Hair Length. Without it CCGP Set Hair cuts the hair with the groom
			// component's Hair Length Scale
			const bool bSex = SexStyles.FindRef(MeshKey) == HC.Styles.Num();
			if (!GHairDeformer)
			{
				continue;
			}
			if (!Deformers.Contains(bSex))
			{
				Deformers.Add(bSex, BuildHairDeformer(bSex, Packages));
			}
			if (!(E.Deformer = Deformers[bSex]))
			{
				return false;
			}
		}
	}
	Set->MarkPackageDirty();
	Packages.Add(Set->GetPackage());
	UE_LOG(LogCCGP, Display, TEXT("%s: %d meshes x %d styles; deformers: %s"), *SetName, Set->Meshes.Num(), HC.Styles.Num(),
		*FString::JoinBy(Set->Meshes, TEXT(", "), [](const FCCGPHairMesh& E) { return FString::Printf(TEXT("%s %s"), *GetNameSafe(E.Mesh), *GetNameSafe(E.Deformer)); }));
	return true;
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
	USkeletalMesh* Female = ImportMesh(OutputDir / TEXT("female_base.fbx"), TEXT("SKM_CCGP_Female"), Skeleton, true);
	if (!Base || !Female)
	{
		return 1;
	}
	// skin: T_CCGP_<Sex>_<Set>_BaseColor -> M_CCGP_Skin (Head, Body) / M_CCGP_Eye / M_CCGP_Brow / M_CCGP_Lash /
	// M_CCGP_Hair / M_CCGP_Mouth ->
	// MI_CCGP_<Set> (male + female maps, blended by BodySex) on SKM_CCGP_Base, MI_CCGP_Female_<Set> (female maps
	// only) on SKM_CCGP_Female
	TArray<UPackage*> Packages;
	TMap<FString, UTexture2D*> Tex;
	const int32 NumSets = 7;
	const TCHAR* Sets[NumSets] = {TEXT("Head"), TEXT("Body"), TEXT("Eye"), TEXT("Brow"), TEXT("Lash"), TEXT("Hair"),
		TEXT("Mouth")};
	for (const TCHAR* Sex : {TEXT("Male"), TEXT("Female")})
	{
		for (const TCHAR* Set : Sets)
		{
			const FString File = OutputDir / TEXT("textures") / FString::Printf(TEXT("%s_%s_BaseColor.png"), *FString(Sex).ToLower(), Set);
			UTexture2D* T = ImportTexture(File, FString::Printf(TEXT("T_CCGP_%s_%s_BaseColor"), Sex, Set));
			if (!T)
			{
				return 1;
			}
			Tex.Add(FString(Sex) + Set, T);
			Packages.Add(T->GetPackage());
		}
	}
	TArray<FWrinkleMap> Wrinkles;
	if (!LoadWrinkles(OutputDir / TEXT("textures"), Wrinkles, Packages))
	{
		return 1;
	}
	UMaterial* Skin = SkinMaterial(Tex[TEXT("MaleBody")], Tex[TEXT("FemaleBody")], Wrinkles);
	UMaterial* EyeM = EyeMaterial(Tex[TEXT("MaleEye")], Tex[TEXT("FemaleEye")], OutputDir / TEXT("textures"));
	UMaterial* BrowM = HairMaterial(TEXT("M_CCGP_Brow"), TEXT("Brow"), false, 0.55f, Tex[TEXT("MaleBrow")], Tex[TEXT("FemaleBrow")]);
	UMaterial* LashM = HairMaterial(TEXT("M_CCGP_Lash"), TEXT("Lash"), true, 0.55f, Tex[TEXT("MaleLash")], Tex[TEXT("FemaleLash")]);
	UMaterial* HairM = HairMaterial(TEXT("M_CCGP_Hair"), TEXT("Hair"), false, 0.6f, Tex[TEXT("MaleHair")], Tex[TEXT("FemaleHair")]);
	UMaterial* MouthM = MouthMaterial(Tex[TEXT("MaleMouth")], Tex[TEXT("FemaleMouth")]);
	if (!Skin || !EyeM || !BrowM || !LashM || !HairM || !MouthM)
	{
		return 1;
	}
	Packages.Add(Skin->GetPackage());
	Packages.Add(EyeM->GetPackage());
	Packages.Add(BrowM->GetPackage());
	Packages.Add(LashM->GetPackage());
	Packages.Add(HairM->GetPackage());
	Packages.Add(MouthM->GetPackage());
	UMaterial* Parents[NumSets] = {Skin, Skin, EyeM, BrowM, LashM, HairM, MouthM};
	const TCHAR* Prefixes[NumSets] = {TEXT("BaseColor"), TEXT("BaseColor"), TEXT("Eye"), TEXT("Brow"), TEXT("Lash"), TEXT("Hair"),
		TEXT("Mouth")};
	UMaterialInstanceConstant* MI[2 * NumSets];
	for (int32 k = 0; k < NumSets; ++k)
	{
		UTexture2D* M = Tex[FString(TEXT("Male")) + Sets[k]];
		UTexture2D* F = Tex[FString(TEXT("Female")) + Sets[k]];
		MI[k] = SexInstance(Parents[k], FString::Printf(TEXT("MI_CCGP_%s"), Sets[k]), Prefixes[k], M, F);
		MI[k + NumSets] = SexInstance(Parents[k], FString::Printf(TEXT("MI_CCGP_Female_%s"), Sets[k]), Prefixes[k], F, F);
		if (!MI[k] || !MI[k + NumSets])
		{
			return 1;
		}
		// the wrinkle maps are in the head's UV layout: on for the Head instances only
		for (UMaterialInstanceConstant* I : {MI[k], MI[k + NumSets]})
		{
			UMaterialEditingLibrary::SetMaterialInstanceStaticSwitchParameterValue(I, TEXT("Wrinkles"), k == 0 && Wrinkles.Num() > 0);
		}
		if (k == 0 && Wrinkles.Num())
		{
			// the Wrinkles-on permutation (the generated Custom node HLSL)
			const TArray<FString> Errors = ShaderErrors(MI[k]);
			for (const FString& E : Errors)
			{
				UE_LOG(LogCCGP, Error, TEXT("%s: %s"), *MI[k]->GetName(), *E);
			}
			if (Errors.Num())
			{
				return 1;
			}
			if (FApp::CanEverRender())
			{
				UE_LOG(LogCCGP, Display, TEXT("%s: Wrinkles shaders compiled"), *MI[k]->GetName());
			}
		}
	}
	for (UMaterialInstanceConstant* I : MI)
	{
		Packages.Add(I->GetPackage());
	}
	AssignMaterials(Base, MI[0], MI[1], MI[2], MI[3], MI[4], MI[5], MI[6]);
	AssignMaterials(Female, MI[7], MI[8], MI[9], MI[10], MI[11], MI[12], MI[13]);
	UE_LOG(LogCCGP, Display, TEXT("skin: 14 textures, M_CCGP_Skin, M_CCGP_Eye, M_CCGP_Brow, M_CCGP_Lash, M_CCGP_Hair, M_CCGP_Mouth, MI_CCGP_Head/Body/Eye/Brow/Lash/Hair/Mouth (Base), MI_CCGP_Female_* (Female)"));
	FString DumpDir, DumpMorphs;
	FParse::Value(*Params, TEXT("DumpLODs="), DumpDir);
	FParse::Value(*Params, TEXT("DumpMorphs="), DumpMorphs, false);
	TArray<FString> DumpMorphNames;
	DumpMorphs.ParseIntoArray(DumpMorphNames, TEXT(","));
	for (USkeletalMesh* Mesh : {Base, Female})
	{
		MakeLODs(Mesh);
		if (!DumpDir.IsEmpty())
		{
			DumpLODs(Mesh, DumpDir, DumpMorphNames);
		}
		TArray<FString> Morphs;
		for (UMorphTarget* T : Mesh->GetMorphTargets())
		{
			Morphs.Add(T->GetName());
		}
		UE_LOG(LogCCGP, Display, TEXT("%s morph targets: %s"), *Mesh->GetName(), *FString::Join(Morphs, TEXT(", ")));
	}

	TArray<TPair<FName, TArray<FCCGPBoneOffset>>> Joints;
	Joints.Emplace(FName(TEXT("Body_Sex")), JointOffsets(Base, Female));
	for (TPair<FName, TArray<FCCGPBoneOffset>>& J : FileJointOffsets(Base, OutputDir / TEXT("ccgp_joint_offsets.json")))
	{
		Joints.Emplace(J.Key, MoveTemp(J.Value));
	}
	UAnimBlueprint* ABP = PostProcessBlueprint(Skeleton, Base, Joints);
	if (!ABP)
	{
		return 1;
	}
	Base->Modify();
	Base->SetPostProcessAnimBlueprint(ABP->GeneratedClass.Get());
	Female->Modify();                                  // (Body Sex does nothing without the Body_Sex morph target)
	Female->SetPostProcessAnimBlueprint(ABP->GeneratedClass.Get());
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();
	UPhysicsAsset* PhysicsAsset = BodyPhysicsAsset(Base);
	if (!PhysicsAsset)
	{
		return 1;
	}
	Female->SetPhysicsAsset(PhysicsAsset);
	Packages.Add(PhysicsAsset->GetPackage());
	Packages.Append({Base->GetPackage(), Female->GetPackage(), ABP->GetPackage()});
	// the wrinkle curves also drive the same-named material parameters (morph target + material curves): flagged on
	// the skeleton and on the meshes' own curve metadata (which overrides the skeleton's)
	const TArray<FName> WCurves = WrinkleCurves(Wrinkles);
	if (WCurves.Num())
	{
		Skeleton->Modify();
		for (const FName C : WCurves)
		{
			Skeleton->AccumulateCurveMetaData(C, true, false);
		}
		for (USkeletalMesh* Mesh : {Base, Female})
		{
			if (UAnimCurveMetaData* Meta = Mesh->GetAssetUserData<UAnimCurveMetaData>())
			{
				for (const FName C : WCurves)
				{
					if (Meta->GetCurveMetaData(C))
					{
						Meta->SetCurveMetaDataMaterial(C, true);
					}
				}
			}
		}
		Packages.Add(Skeleton->GetPackage());
		UE_LOG(LogCCGP, Display, TEXT("wrinkles: %d maps, %d curves flagged Material"), Wrinkles.Num(), WCurves.Num());
	}
	// A_CCGP_FaceTest from scripts/face_test.json; -FaceTest=<dir>: played through the face guard, sampled, dumped
	FFaceTest Test;
	if (LoadFaceTest(FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / TEXT("../../scripts/face_test.json")), Test))
	{
		UAnimSequence* Seq = FaceTestSequence(Test, Skeleton, Base);
		Packages.Add(Seq->GetPackage());
		FString TestDir;
		FParse::Value(*Params, TEXT("FaceTest="), TestDir);
		if (!TestDir.IsEmpty())
		{
			for (USkeletalMesh* Mesh : {Base, Female})
			{
				RunFaceTest(Mesh, Seq, Test, TestDir);
			}
		}
	}
	if (FParse::Param(*Params, TEXT("BodyTest")))
	{
		RunBodyTest(Base);
	}
	// the hair grooms (output/grooms: scripts/export_grooms.py), when there (-NoGrooms: skipped). Their axes:
	// -GroomConversion=rx,ry,rz,sx,sy,sz (the import's rotation, degrees, and scale; default Alembic Y up, metres)
	const FString GroomDir = OutputDir / TEXT("grooms");
	GHairDeformer = FParse::Param(*Params, TEXT("HairDeformer"));
	if (FPaths::DirectoryExists(GroomDir) && !FParse::Param(*Params, TEXT("NoGrooms")))
	{
		FVector GRot(90.0, 0.0, 0.0), GScale(100.0, -100.0, 100.0);
		FString Conv;
		if (FParse::Value(*Params, TEXT("GroomConversion="), Conv))
		{
			TArray<FString> C;
			Conv.ParseIntoArray(C, TEXT(","));
			if (C.Num() == 6)
			{
				GRot = FVector(FCString::Atod(*C[0]), FCString::Atod(*C[1]), FCString::Atod(*C[2]));
				GScale = FVector(FCString::Atod(*C[3]), FCString::Atod(*C[4]), FCString::Atod(*C[5]));
			}
		}
		TMap<FString, TArray<UGroomAsset*>> Grooms;
		TMap<FString, TArray<UGroomBindingAsset*>> Bindings;
		if (!SetupGrooms(GroomDir, {{TEXT("Base"), Base}, {TEXT("Female"), Female}}, GRot, GScale, Packages, Grooms, Bindings))
		{
			return 1;
		}
	}
	const bool bSaved = UEditorLoadingAndSavingUtils::SavePackages(Packages, false);
	UE_LOG(LogCCGP, Display, TEXT("%s %d packages"), bSaved ? TEXT("saved") : TEXT("SAVE FAILED"), Packages.Num());
	return bSaved ? 0 : 1;
}
