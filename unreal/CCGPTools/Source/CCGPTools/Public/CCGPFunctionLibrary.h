#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "CCGPFunctionLibrary.generated.h"

class UGroomAsset;
class UGroomBindingAsset;
class UGroomComponent;
class UMaterialInstanceDynamic;
class UMeshDeformer;
class USkeletalMesh;
class USkeletalMeshComponent;

/** The hair styles: the grooms' order (scripts/build_hair_groom.py STYLES, output/grooms/hair_colors.json) */
UENUM(BlueprintType)
enum class ECCGPHairStyle : uint8
{
	LongParted UMETA(DisplayName = "Long, side parting"),
	LongSweptBack UMETA(DisplayName = "Long, swept back"),
	Short UMETA(DisplayName = "Short"),
	CrewCut UMETA(DisplayName = "Crew cut"),
};

/** The hair colours: Custom (Melanin, Redness), then the presets (build_hair_groom.py COLORS: M_CCGP_HairStrands'
 *  HairColor parameter, 0 = Custom) */
UENUM(BlueprintType)
enum class ECCGPHairColor : uint8
{
	Custom UMETA(DisplayName = "Custom (Melanin, Redness)"),
	Black,
	DarkBrown UMETA(DisplayName = "Dark brown"),
	Brown,
	LightBrown UMETA(DisplayName = "Light brown"),
	DarkBlond UMETA(DisplayName = "Dark blond"),
	Blond,
	PlatinumBlond UMETA(DisplayName = "Platinum blond"),
	Auburn,
	Red,
	StrawberryBlond UMETA(DisplayName = "Strawberry blond"),
	White,
	Pink UMETA(DisplayName = "Pink (dyed)"),
	Blue UMETA(DisplayName = "Blue (dyed)"),
	Purple UMETA(DisplayName = "Purple (dyed)"),
};

/** The lock colours: the presets (ECCGPHairColor without Custom; M_CCGP_HairStrands' LockColor parameter) */
UENUM(BlueprintType)
enum class ECCGPLockColor : uint8
{
	Black,
	DarkBrown UMETA(DisplayName = "Dark brown"),
	Brown,
	LightBrown UMETA(DisplayName = "Light brown"),
	DarkBlond UMETA(DisplayName = "Dark blond"),
	Blond,
	PlatinumBlond UMETA(DisplayName = "Platinum blond"),
	Auburn,
	Red,
	StrawberryBlond UMETA(DisplayName = "Strawberry blond"),
	White,
	Pink UMETA(DisplayName = "Pink (dyed)"),
	Blue UMETA(DisplayName = "Blue (dyed)"),
	Purple UMETA(DisplayName = "Purple (dyed)"),
};

/** One mesh's grooms and their bindings to it, in ECCGPHairStyle's order */
USTRUCT(BlueprintType)
struct FCCGPHairMesh
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TObjectPtr<USkeletalMesh> Mesh;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<TObjectPtr<UGroomAsset>> Grooms;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<TObjectPtr<UGroomBindingAsset>> Bindings;

	/** On a mesh with Body_Sex (SKM_CCGP_Base), per style the female hair in the male rest shape, and its bindings:
	 *  CCGP Set Hair takes them from Body Sex 0.5 when there is no deformer. The binding turns each strand with its
	 *  root's triangle as the Body_Sex morph tilts it, which gives the female hair back; the male hair turned that way
	 *  would stick out (on the nape and by the ears the morph tilts the skin by up to tens of degrees) */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<TObjectPtr<UGroomAsset>> FemaleGrooms;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<TObjectPtr<UGroomBindingAsset>> FemaleBindings;

	/** Per style: the female groom needs the mesh at LOD 0. The binding turns the strands with the triangles of the
	 *  mesh LOD shown, and the female hair is made for LOD 0's; the reduced LODs' coarser triangles turn long strands
	 *  by other angles (they would stick out by up to tens of cm). CCGP Set Hair then renders the mesh at LOD 0 while
	 *  that groom is on (its forced rendered LOD; back to automatic LODs after). CCGPSetup sets it where a LOD puts strands over 5 cm off */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<bool> FemaleNeedsLOD0;

	/** The grooms' deformer, only with CCGPSetup -HairDeformer (experimental: it does not work in UE 5.8's editor yet):
	 *  on a mesh with Body_Sex the Body Sex blend (DG_CCGP_HairSex: the male hair blends into the female hair, as in
	 *  Blender; else DG_CCGP_HairTrim); the grooms carry its attributes. None: the grooms only follow the mesh */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TObjectPtr<UMeshDeformer> Deformer;
};

/** The CCGP grooms (DA_CCGP_Hair, made by CCGPSetup): per skeletal mesh, a groom and binding per style */
UCLASS(BlueprintType)
class CCGPTOOLS_API UCCGPHairSet : public UDataAsset
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "CCGP")
	TArray<FCCGPHairMesh> Meshes;
};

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

	/** Sets Hair (a groom component attached to the character's mesh) to HairStyle's groom and binding for the mesh it
	 *  is attached to (from HairSet; unchanged if already set) and its material's colour parameters (a dynamic
	 *  material instance is made if needed): HairColor, or with Custom HairMelanin / HairRedness (0-1), locks of
	 *  HairLockColor on HairLocks (0-1) of the hair, HairTips (0-1) lighter tips; HairLength (cm, 0-60) cuts each strand
	 *  to HairLength / 60 of its length (the groom's Hair Length Scale; 60: as imported). BodySex: from 0.5 the female
	 *  hair (the style's female groom, if HairSet has one for the mesh); with a hair deformer (CCGPSetup -HairDeformer)
	 *  the hair blends instead (0 male - 1 female hair) */
	UFUNCTION(BlueprintCallable, Category = "CCGP", meta = (DisplayName = "CCGP Set Hair"))
	static void SetHair(UGroomComponent* Hair, UCCGPHairSet* HairSet, ECCGPHairStyle HairStyle, float HairLength, ECCGPHairColor HairColor,
		float HairMelanin, float HairRedness, ECCGPLockColor HairLockColor, float HairLocks, float HairTips, float BodySex);
};
