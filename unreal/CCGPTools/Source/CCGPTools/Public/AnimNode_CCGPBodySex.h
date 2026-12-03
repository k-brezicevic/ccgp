#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimNodeBase.h"
#include "AnimNode_CCGPBodySex.generated.h"

/** Local (parent-space) translation added to a bone at Body_Sex = 1 */
USTRUCT(BlueprintType)
struct CCGPTOOLS_API FCCGPBoneOffset
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "CCGP")
	FName Bone;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "CCGP")
	FVector Offset = FVector::ZeroVector;
};

/**
 * Moves the joints with the Body_Sex morph target: adds weight x offset to each listed bone's local translation,
 * weight = the mesh component's morph target value (Set Morph Target). The offsets take the male joints of
 * SKM_CCGP_Base to the female joints (rotations stay); the morph target is joint-compensated to match.
 * Meant for the skeletal mesh's Post Process Anim Blueprint (Input Pose -> this -> Output Pose).
 */
USTRUCT(BlueprintInternalUseOnly)
struct CCGPTOOLS_API FAnimNode_CCGPBodySex : public FAnimNode_Base
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = Links)
	FPoseLink Source;

	/** morph target whose value drives the joints */
	UPROPERTY(EditAnywhere, Category = Settings)
	FName MorphTarget = TEXT("Body_Sex");

	/** filled by the CCGPSetup commandlet from the base and female reference skeletons */
	UPROPERTY(EditAnywhere, Category = Settings)
	TArray<FCCGPBoneOffset> Offsets;

	virtual void Initialize_AnyThread(const FAnimationInitializeContext& Context) override;
	virtual void CacheBones_AnyThread(const FAnimationCacheBonesContext& Context) override;
	virtual void Update_AnyThread(const FAnimationUpdateContext& Context) override;
	virtual void Evaluate_AnyThread(FPoseContext& Output) override;
	virtual void GatherDebugData(FNodeDebugData& DebugData) override;
	virtual bool HasPreUpdate() const override { return true; }
	virtual void PreUpdate(const UAnimInstance* InAnimInstance) override;

private:
	float Weight = 0.f;
	TArray<FCompactPoseBoneIndex> BoneIndices;
	TArray<FVector> BoneOffsets;
};
