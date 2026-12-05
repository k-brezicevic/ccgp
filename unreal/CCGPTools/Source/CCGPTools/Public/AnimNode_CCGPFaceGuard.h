#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimNodeBase.h"
#include "AnimNode_CCGPFaceGuard.generated.h"

/**
 * Keeps ARKit expression curves (Live Link Face, animations) within what the CCGP morph targets can show without the
 * face crossing itself. Morph targets blend linearly, so some combinations push one part of the mouth through another;
 * this rewrites the curves on the pose before they reach the morph targets:
 * - tongueOut is played in two stages: up to TongueSplit it drives CCGP_tongueLift (the tongue rising behind the
 *   lower teeth), beyond it tongueOut proper (forward and out over them). jawOpen is raised to at least
 *   TongueJaw(tongueOut): the tongue only comes out of a mouth open enough for it.
 * - mouthClose is capped by jawOpen (it closes the lips of an open jaw; more would push them through each other).
 * - mouthFunnel + mouthPucker is capped at MaxFunnelPucker (both scaled down).
 * Curves set on the component (Set Morph Target) bypass the pose and are not guarded.
 * Meant for the skeletal mesh's Post Process Anim Blueprint (Input Pose -> this -> Output Pose).
 */
USTRUCT(BlueprintInternalUseOnly)
struct CCGPTOOLS_API FAnimNode_CCGPFaceGuard : public FAnimNode_Base
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = Links)
	FPoseLink Source;

	UPROPERTY(EditAnywhere, Category = Settings)
	bool bGuardTongue = true;

	UPROPERTY(EditAnywhere, Category = Settings)
	bool bGuardMouthClose = true;

	UPROPERTY(EditAnywhere, Category = Settings)
	bool bGuardFunnelPucker = true;

	/** tongueOut value at which CCGP_tongueLift is full and tongueOut proper starts */
	UPROPERTY(EditAnywhere, Category = Settings, meta = (ClampMin = "0.05", ClampMax = "0.95"))
	float TongueSplit = 0.35f;

	/** (tongueOut, least jawOpen) points, piecewise linear: measured on both meshes (no faces crossing above it) */
	UPROPERTY(EditAnywhere, Category = Settings)
	TArray<FVector2D> TongueJaw = {{0.0, 0.0}, {0.3, 0.0}, {0.35, 0.15}, {0.45, 0.4}, {0.6, 0.85}, {0.8, 0.95}, {1.0, 1.0}};

	UPROPERTY(EditAnywhere, Category = Settings)
	float MaxFunnelPucker = 1.3f;

	virtual void Initialize_AnyThread(const FAnimationInitializeContext& Context) override;
	virtual void CacheBones_AnyThread(const FAnimationCacheBonesContext& Context) override;
	virtual void Update_AnyThread(const FAnimationUpdateContext& Context) override;
	virtual void Evaluate_AnyThread(FPoseContext& Output) override;
	virtual void GatherDebugData(FNodeDebugData& DebugData) override;

	/** the guard on plain values (jawOpen, mouthClose, mouthFunnel, mouthPucker, tongueOut in; CCGP_tongueLift out) */
	void Apply(float& JawOpen, float& MouthClose, float& Funnel, float& Pucker, float& TongueOut, float& TongueLift) const;

private:
	float LeastJaw(float Tongue) const;
	float LastTongue = 0.f;
	float LastJawRaise = 0.f;
};
