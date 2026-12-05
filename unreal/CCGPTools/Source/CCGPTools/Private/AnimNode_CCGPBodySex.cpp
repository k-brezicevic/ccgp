#include "AnimNode_CCGPBodySex.h"

#include "Animation/AnimInstance.h"
#include "Animation/AnimInstanceProxy.h"
#include "Components/SkeletalMeshComponent.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimNode_CCGPBodySex)

void FAnimNode_CCGPBodySex::Initialize_AnyThread(const FAnimationInitializeContext& Context)
{
	FAnimNode_Base::Initialize_AnyThread(Context);
	Source.Initialize(Context);
}

void FAnimNode_CCGPBodySex::CacheBones_AnyThread(const FAnimationCacheBonesContext& Context)
{
	Source.CacheBones(Context);
	const FBoneContainer& Bones = Context.AnimInstanceProxy->GetRequiredBones();
	BoneIndices.Reset();
	BoneOffsets.Reset();
	for (const FCCGPBoneOffset& O : Offsets)
	{
		const int32 MeshIndex = Bones.GetPoseBoneIndexForBoneName(O.Bone);
		if (MeshIndex == INDEX_NONE)
		{
			continue;
		}
		const FCompactPoseBoneIndex Index = Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshIndex));
		if (Index.IsValid())
		{
			BoneIndices.Add(Index);
			BoneOffsets.Add(O.Offset);
		}
	}
}

void FAnimNode_CCGPBodySex::Update_AnyThread(const FAnimationUpdateContext& Context)
{
	Source.Update(Context);
}

void FAnimNode_CCGPBodySex::PreUpdate(const UAnimInstance* InAnimInstance)
{
	const USkeletalMeshComponent* Mesh = InAnimInstance ? InAnimInstance->GetSkelMeshComponent() : nullptr;
	Weight = Mesh ? Mesh->GetMorphTarget(MorphTarget) : 0.f;
}

void FAnimNode_CCGPBodySex::Evaluate_AnyThread(FPoseContext& Output)
{
	Source.Evaluate(Output);
	if (Weight == 0.f)
	{
		return;
	}
	for (int32 i = 0; i < BoneIndices.Num(); ++i)
	{
		Output.Pose[BoneIndices[i]].AddToTranslation(BoneOffsets[i] * Weight);
	}
}

void FAnimNode_CCGPBodySex::GatherDebugData(FNodeDebugData& DebugData)
{
	DebugData.AddDebugItem(FString::Printf(TEXT("CCGP Body Joints (%s = %.2f, %d bones)"), *MorphTarget.ToString(), Weight,
		BoneIndices.Num()));
	Source.GatherDebugData(DebugData.BranchFlow(1.f));
}
