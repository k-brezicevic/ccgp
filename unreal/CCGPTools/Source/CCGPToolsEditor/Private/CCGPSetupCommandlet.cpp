#include "CCGPSetupCommandlet.h"

#include "AnimGraphNode_CCGPBodySex.h"
#include "AnimGraphNode_CCGPFaceGuard.h"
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
#include "Materials/MaterialExpressionComponentMask.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionLinearInterpolate.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "Materials/MaterialExpressionStaticSwitchParameter.h"
#include "Materials/MaterialExpressionTextureCoordinate.h"
#include "Materials/MaterialExpressionTextureObjectParameter.h"
#include "Materials/MaterialExpressionTextureSampleParameter2D.h"
#include "Materials/MaterialInstanceConstant.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Misc/Paths.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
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
 * also their alpha, lerped */
UMaterialExpressionLinearInterpolate* SexBlend(UMaterial* M, const TCHAR* Prefix, UTexture2D* DefaultMale,
	UTexture2D* DefaultFemale, bool& bOk, UMaterialExpressionLinearInterpolate** Alpha = nullptr)
{
	UMaterialExpressionTextureSampleParameter2D* Tex[2];
	UTexture2D* TexDefaults[2] = {DefaultMale, DefaultFemale};
	for (int32 i = 0; i < 2; ++i)
	{
		Tex[i] = NewExpression<UMaterialExpressionTextureSampleParameter2D>(M, -1200, -400 + 300 * i);
		Tex[i]->ParameterName = FName(FString::Printf(TEXT("%s_%s"), Prefix, i ? TEXT("Female") : TEXT("Male")));
		Tex[i]->Group = TEXT("CCGP");
		Tex[i]->Texture = TexDefaults[i];
		Tex[i]->SamplerType = SAMPLERTYPE_Color;
	}
	UMaterialExpressionScalarParameter* BodySex = Scalar(M, TEXT("BodySex"), 0.f, 0, 200);
	UMaterialExpressionLinearInterpolate* Lerp = NewExpression<UMaterialExpressionLinearInterpolate>(M, -850, -250);
	bOk = UMaterialEditingLibrary::ConnectMaterialExpressions(Tex[0], TEXT("RGB"), Lerp, TEXT("A")) &&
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
 * M_CCGP_Eye (the eyeballs): lerp(Eye_Male, Eye_Female, BodySex), no skin tone; Clear Coat shading: a glossy coat
 * (the wet cornea, ClearCoatRoughness) over a satin sclera / iris (Roughness, low Specular: the reflection is the
 * coat's), as the Blender material.
 */
UMaterial* EyeMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_Eye"), MSM_ClearCoat);
	if (!M)
	{
		return nullptr;
	}
	bool bOk = false;
	UMaterialExpressionLinearInterpolate* Lerp = SexBlend(M, TEXT("Eye"), DefaultMale, DefaultFemale, bOk);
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

/** UV channel Index (TexCoord node) */
UMaterialExpressionTextureCoordinate* TexCoord(UMaterial* M, int32 Index, int32 Y)
{
	UMaterialExpressionTextureCoordinate* T = NewExpression<UMaterialExpressionTextureCoordinate>(M, -900, Y);
	T->CoordinateIndex = Index;
	return T;
}

/** a Custom node's inputs, named */
void CustomInputs(UMaterialExpressionCustom* C, std::initializer_list<const TCHAR*> Names)
{
	C->Inputs.Reset();
	for (const TCHAR* N : Names)
	{
		C->Inputs.AddDefaulted_GetRef().InputName = N;
	}
}

/**
 * M_CCGP_Brow / M_CCGP_Lash / M_CCGP_Hair (the brow and lash cards and the scalp hair shell, scripts/build_brows.py,
 * build_lashes.py, build_hair.py): lerp(<Prefix>_Male, <Prefix>_Female, BodySex), colour = the hair map's RGB,
 * opacity mask = its alpha (Masked, dithered), no skin tone; the lashes two-sided; as the Blender materials.
 * bBald (the shell): the opacity also fades out where Baldness (Custom Primitive Data 5) passes the balding order
 * (UV channel 3: male, female; lerped by BodySex) by 0.1 (scripts/build_hair_cards.py).
 */
UMaterial* HairMaterial(const FString& Name, const TCHAR* Prefix, bool bTwoSided, float DefaultRoughness,
	UTexture2D* DefaultMale, UTexture2D* DefaultFemale, bool bBald = false)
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
	UMaterialExpression* Opacity = Alpha;
	if (bBald)
	{
		UMaterialExpressionCustom* Fade = NewExpression<UMaterialExpressionCustom>(M, -550, 100);
		Fade->Description = TEXT("Baldness Fade");
		Fade->OutputType = CMOT_Float1;
		Fade->Code = TEXT("return Alpha * saturate((lerp(Order.x, Order.y, BodySex) - Baldness) * 10 + 1);");
		CustomInputs(Fade, {TEXT("Alpha"), TEXT("Order"), TEXT("BodySex"), TEXT("Baldness")});
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Alpha, TEXT(""), Fade, TEXT("Alpha")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(TexCoord(M, 3, 750), TEXT(""), Fade, TEXT("Order")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(Scalar(M, TEXT("BodySex"), 0.f, 0, 200), TEXT(""), Fade, TEXT("BodySex")) &&
			UMaterialEditingLibrary::ConnectMaterialExpressions(Scalar(M, TEXT("Baldness"), 0.f, 5, 850), TEXT(""), Fade, TEXT("Baldness"));
		Opacity = Fade;
	}
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialProperty(Lerp, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Opacity, TEXT(""), MP_OpacityMask) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Roughness, TEXT(""), MP_Roughness) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(Specular, TEXT(""), MP_Specular);
	return Finish(M, bOk);
}

/**
 * M_CCGP_HairCard (the hair cards, scripts/build_hair_cards.py; two-sided, Masked, dithered): the strand maps
 * HairCard_Male / HairCard_Female (straight strands in the left half, curly in the right, blended by HairCurl; then
 * by BodySex). The opacity also hides what the sliders take away (Custom Primitive Data, per character, set by the
 * character blueprint), from the per-card data in UV channels 1-3 (1: s = cm from the root, random; 2: male, female
 * hair coverage; 3: male, female balding order):
 *   HairLength (3, cm): s < HairLength x (0.8 + 0.4 frac(random x 13.7)) x (1 - 0.35 hash(strand column)); 0 = no cards
 *   HairDensity (4): random < HairDensity
 *   Baldness (5): balding order > Baldness
 *   HairCurl (6): the curly half (the Hair_Curl morph target bends the cards: set both)
 *   and the sex's coverage > 0.5. As the Blender material (the ragged cut's hash differs).
 */
UMaterial* HairCardMaterial(UTexture2D* DefaultMale, UTexture2D* DefaultFemale)
{
	UMaterial* M = NewMaterial(TEXT("M_CCGP_HairCard"), MSM_DefaultLit);
	if (!M)
	{
		return nullptr;
	}
	M->TwoSided = true;
	M->BlendMode = BLEND_Masked;
	M->OpacityMaskClipValue = 0.4f;
	M->DitherOpacityMask = true;
	UMaterialExpressionCustom* Card = NewExpression<UMaterialExpressionCustom>(M, -500, 0);
	Card->Description = TEXT("Hair Card");
	Card->OutputType = CMOT_Float4;
	Card->Code = TEXT(
		"float2 o = float2(0.5, 0.0);\n"
		"float4 m = lerp(Texture2DSample(TexM, TexMSampler, UV0), Texture2DSample(TexM, TexMSampler, UV0 + o), Curl);\n"
		"float4 f = lerp(Texture2DSample(TexF, TexFSampler, UV0), Texture2DSample(TexF, TexFSampler, UV0 + o), Curl);\n"
		"float4 c = lerp(m, f, BodySex);\n"
		"float s = UV1.x, r = UV1.y;\n"
		"float lf = 0.8 + 0.4 * frac(r * 13.7);\n"
		"float h = frac(sin((floor(UV0.x * 256.0) + r * 17.0) * 12.9898) * 43758.5453);\n"
		"float vis = step(s, Length * lf * (1.0 - 0.35 * h)) * step(r, Density)\n"
		"    * step(0.5, lerp(UV2.x, UV2.y, BodySex)) * step(Baldness, lerp(UV3.x, UV3.y, BodySex));\n"
		"return float4(c.rgb, c.a * vis * (Length > 0.0));");
	CustomInputs(Card, {TEXT("TexM"), TEXT("TexF"), TEXT("UV0"), TEXT("UV1"), TEXT("UV2"), TEXT("UV3"), TEXT("BodySex"),
		TEXT("Length"), TEXT("Density"), TEXT("Baldness"), TEXT("Curl")});
	bool bOk = true;
	UTexture2D* Defaults[2] = {DefaultMale, DefaultFemale};
	const TCHAR* TexIn[2] = {TEXT("TexM"), TEXT("TexF")};
	for (int32 i = 0; i < 2; ++i)
	{
		UMaterialExpressionTextureObjectParameter* T = NewExpression<UMaterialExpressionTextureObjectParameter>(M, -1200, -400 + 300 * i);
		T->ParameterName = FName(FString::Printf(TEXT("HairCard_%s"), i ? TEXT("Female") : TEXT("Male")));
		T->Group = TEXT("CCGP");
		T->Texture = Defaults[i];
		T->SamplerType = SAMPLERTYPE_Color;
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(T, TEXT(""), Card, TexIn[i]);
	}
	const TCHAR* UVIn[4] = {TEXT("UV0"), TEXT("UV1"), TEXT("UV2"), TEXT("UV3")};
	for (int32 i = 0; i < 4; ++i)
	{
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(TexCoord(M, i, 200 + 100 * i), TEXT(""), Card, UVIn[i]);
	}
	struct FIn { const TCHAR* Pin; const TCHAR* Name; float Default; int32 Data; };
	const FIn Ins[] = {{TEXT("BodySex"), TEXT("BodySex"), 0.f, 0}, {TEXT("Length"), TEXT("HairLength"), 0.f, 3},
		{TEXT("Density"), TEXT("HairDensity"), 1.f, 4}, {TEXT("Baldness"), TEXT("Baldness"), 0.f, 5},
		{TEXT("Curl"), TEXT("HairCurl"), 0.f, 6}};
	int32 Y = 650;
	for (const FIn& In : Ins)
	{
		bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Scalar(M, In.Name, In.Default, In.Data, Y), TEXT(""), Card, In.Pin);
		Y += 100;
	}
	UMaterialExpressionComponentMask* RGB = NewExpression<UMaterialExpressionComponentMask>(M, -250, -100);
	RGB->R = RGB->G = RGB->B = true;
	RGB->A = false;
	UMaterialExpressionComponentMask* A = NewExpression<UMaterialExpressionComponentMask>(M, -250, 100);
	A->R = A->G = A->B = false;
	A->A = true;
	UMaterialExpressionScalarParameter* Roughness = Scalar(M, TEXT("Roughness"), 0.6f, -1, 1200);
	UMaterialExpressionScalarParameter* Specular = Scalar(M, TEXT("Specular"), 0.25f, -1, 1300);
	bOk = bOk && UMaterialEditingLibrary::ConnectMaterialExpressions(Card, TEXT(""), RGB, TEXT("")) &&
		UMaterialEditingLibrary::ConnectMaterialExpressions(Card, TEXT(""), A, TEXT("")) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(RGB, TEXT(""), MP_BaseColor) &&
		UMaterialEditingLibrary::ConnectMaterialProperty(A, TEXT(""), MP_OpacityMask) &&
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

/** slot "Head..." -> Head, "Body..." -> Body, "Eye..." -> Eye, "Brow..." -> Brow, "Lash..." -> Lash, "HairCard..." ->
 * HairCard, "Hair..." -> Hair, "Mouth..." -> Mouth */
void AssignMaterials(USkeletalMesh* Mesh, UMaterialInterface* Head, UMaterialInterface* Body, UMaterialInterface* Eye,
	UMaterialInterface* Brow, UMaterialInterface* Lash, UMaterialInterface* Hair, UMaterialInterface* Mouth,
	UMaterialInterface* HairCard)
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
		else if (S.StartsWith(TEXT("HairCard")))
		{
			Slot.MaterialInterface = HairCard;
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
	// from HideFromLOD on, the mouth interior, the lash cards and the hair cards are hidden: the reduced cheeks cut
	// inwards by more than the bag's 1.5 mm clearance (it would show through), and the cards break up; the shell's
	// buzz cut stays, the rest is a few pixels there
	FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	for (int32 L = HideFromLOD; L < Model->LODModels.Num(); ++L)
	{
		for (FSkelMeshSection& S : Model->LODModels[L].Sections)
		{
			const FString Slot = Mesh->GetMaterials().IsValidIndex(S.MaterialIndex)
				? Mesh->GetMaterials()[S.MaterialIndex].MaterialSlotName.ToString() : FString();
			if (Slot.StartsWith(TEXT("Mouth")) || Slot.StartsWith(TEXT("Lash")) || Slot.StartsWith(TEXT("HairCard")))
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
	// M_CCGP_Hair / M_CCGP_Mouth / M_CCGP_HairCard ->
	// MI_CCGP_<Set> (male + female maps, blended by BodySex) on SKM_CCGP_Base, MI_CCGP_Female_<Set> (female maps
	// only) on SKM_CCGP_Female
	TArray<UPackage*> Packages;
	TMap<FString, UTexture2D*> Tex;
	const int32 NumSets = 8;
	const TCHAR* Sets[NumSets] = {TEXT("Head"), TEXT("Body"), TEXT("Eye"), TEXT("Brow"), TEXT("Lash"), TEXT("Hair"),
		TEXT("Mouth"), TEXT("HairCard")};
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
	UMaterial* EyeM = EyeMaterial(Tex[TEXT("MaleEye")], Tex[TEXT("FemaleEye")]);
	UMaterial* BrowM = HairMaterial(TEXT("M_CCGP_Brow"), TEXT("Brow"), false, 0.55f, Tex[TEXT("MaleBrow")], Tex[TEXT("FemaleBrow")]);
	UMaterial* LashM = HairMaterial(TEXT("M_CCGP_Lash"), TEXT("Lash"), true, 0.55f, Tex[TEXT("MaleLash")], Tex[TEXT("FemaleLash")]);
	UMaterial* HairM = HairMaterial(TEXT("M_CCGP_Hair"), TEXT("Hair"), false, 0.6f, Tex[TEXT("MaleHair")], Tex[TEXT("FemaleHair")], true);
	UMaterial* MouthM = MouthMaterial(Tex[TEXT("MaleMouth")], Tex[TEXT("FemaleMouth")]);
	UMaterial* CardM = HairCardMaterial(Tex[TEXT("MaleHairCard")], Tex[TEXT("FemaleHairCard")]);
	if (!Skin || !EyeM || !BrowM || !LashM || !HairM || !MouthM || !CardM)
	{
		return 1;
	}
	Packages.Add(Skin->GetPackage());
	Packages.Add(EyeM->GetPackage());
	Packages.Add(BrowM->GetPackage());
	Packages.Add(LashM->GetPackage());
	Packages.Add(HairM->GetPackage());
	Packages.Add(MouthM->GetPackage());
	Packages.Add(CardM->GetPackage());
	UMaterial* Parents[NumSets] = {Skin, Skin, EyeM, BrowM, LashM, HairM, MouthM, CardM};
	const TCHAR* Prefixes[NumSets] = {TEXT("BaseColor"), TEXT("BaseColor"), TEXT("Eye"), TEXT("Brow"), TEXT("Lash"), TEXT("Hair"),
		TEXT("Mouth"), TEXT("HairCard")};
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
		if ((k == 0 && Wrinkles.Num()) || k == 5 || k == 7)
		{
			// the Custom node HLSL: the Wrinkles-on permutation, the shell's baldness fade, the hair cards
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
				UE_LOG(LogCCGP, Display, TEXT("%s: shaders compiled"), *MI[k]->GetName());
			}
		}
	}
	for (UMaterialInstanceConstant* I : MI)
	{
		Packages.Add(I->GetPackage());
	}
	AssignMaterials(Base, MI[0], MI[1], MI[2], MI[3], MI[4], MI[5], MI[6], MI[7]);
	AssignMaterials(Female, MI[8], MI[9], MI[10], MI[11], MI[12], MI[13], MI[14], MI[15]);
	UE_LOG(LogCCGP, Display, TEXT("skin: 16 textures, M_CCGP_Skin, M_CCGP_Eye, M_CCGP_Brow, M_CCGP_Lash, M_CCGP_Hair, M_CCGP_Mouth, M_CCGP_HairCard, MI_CCGP_Head/Body/Eye/Brow/Lash/Hair/Mouth/HairCard (Base), MI_CCGP_Female_* (Female)"));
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
	if (!Female->GetPhysicsAsset() && Base->GetPhysicsAsset())
	{
		Female->SetPhysicsAsset(Base->GetPhysicsAsset());
	}
	Female->Modify();                                  // (Body Sex does nothing without the Body_Sex morph target)
	Female->SetPostProcessAnimBlueprint(ABP->GeneratedClass.Get());
	FSkinnedAssetCompilingManager::Get().FinishAllCompilation();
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
	const bool bSaved = UEditorLoadingAndSavingUtils::SavePackages(Packages, false);
	UE_LOG(LogCCGP, Display, TEXT("%s %d packages"), bSaved ? TEXT("saved") : TEXT("SAVE FAILED"), Packages.Num());
	return bSaved ? 0 : 1;
}
