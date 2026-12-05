#include "AnimNode_CCGPFaceGuard.h"

#include "Animation/AnimInstanceProxy.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimNode_CCGPFaceGuard)

namespace
{
const FName NJawOpen(TEXT("jawOpen"));
const FName NMouthClose(TEXT("mouthClose"));
const FName NFunnel(TEXT("mouthFunnel"));
const FName NPucker(TEXT("mouthPucker"));
const FName NTongueOut(TEXT("tongueOut"));
const FName NTongueLift(TEXT("CCGP_tongueLift"));
}

void FAnimNode_CCGPFaceGuard::Initialize_AnyThread(const FAnimationInitializeContext& Context)
{
	FAnimNode_Base::Initialize_AnyThread(Context);
	Source.Initialize(Context);
}

void FAnimNode_CCGPFaceGuard::CacheBones_AnyThread(const FAnimationCacheBonesContext& Context)
{
	Source.CacheBones(Context);
}

void FAnimNode_CCGPFaceGuard::Update_AnyThread(const FAnimationUpdateContext& Context)
{
	Source.Update(Context);
}

float FAnimNode_CCGPFaceGuard::LeastJaw(float Tongue) const
{
	if (TongueJaw.Num() == 0)
	{
		return 0.f;
	}
	if (Tongue <= TongueJaw[0].X)
	{
		return TongueJaw[0].Y;
	}
	for (int32 i = 1; i < TongueJaw.Num(); ++i)
	{
		const FVector2D& A = TongueJaw[i - 1];
		const FVector2D& B = TongueJaw[i];
		if (Tongue <= B.X)
		{
			const double S = B.X > A.X ? (Tongue - A.X) / (B.X - A.X) : 1.0;
			return float(FMath::Lerp(A.Y, B.Y, S));
		}
	}
	return TongueJaw.Last().Y;
}

void FAnimNode_CCGPFaceGuard::Apply(float& JawOpen, float& MouthClose, float& Funnel, float& Pucker, float& TongueOut,
	float& TongueLift) const
{
	TongueLift = 0.f;
	if (bGuardTongue && TongueOut > 0.f)
	{
		const float T = FMath::Min(TongueOut, 1.f);
		JawOpen = FMath::Max(JawOpen, LeastJaw(T));
		const float A = FMath::Clamp(TongueSplit, 0.05f, 0.95f);
		if (T < A)
		{
			TongueLift = T / A;
			TongueOut = 0.f;
		}
		else
		{
			TongueLift = (1.f - T) / (1.f - A);
			TongueOut = (T - A) / (1.f - A);
		}
	}
	if (bGuardMouthClose)
	{
		MouthClose = FMath::Min(MouthClose, JawOpen);
	}
	if (bGuardFunnelPucker && Funnel + Pucker > MaxFunnelPucker)
	{
		const float S = MaxFunnelPucker / (Funnel + Pucker);
		Funnel *= S;
		Pucker *= S;
	}
}

void FAnimNode_CCGPFaceGuard::Evaluate_AnyThread(FPoseContext& Output)
{
	Source.Evaluate(Output);
	FBlendedCurve& C = Output.Curve;
	float Jaw = C.Get(NJawOpen), Close = C.Get(NMouthClose), Funnel = C.Get(NFunnel), Pucker = C.Get(NPucker);
	float Tongue = C.Get(NTongueOut), Lift = 0.f;
	const float Jaw0 = Jaw, Close0 = Close, Funnel0 = Funnel, Pucker0 = Pucker, Tongue0 = Tongue;
	Apply(Jaw, Close, Funnel, Pucker, Tongue, Lift);
	// (only curves that change are written: an absent curve stays absent)
	auto Write = [&C](FName Name, float Value, float Old)
	{
		if (Value != Old)
		{
			C.Set(Name, Value);
		}
	};
	Write(NJawOpen, Jaw, Jaw0);
	Write(NMouthClose, Close, Close0);
	Write(NFunnel, Funnel, Funnel0);
	Write(NPucker, Pucker, Pucker0);
	Write(NTongueOut, Tongue, Tongue0);
	Write(NTongueLift, Lift, 0.f);
	LastTongue = Tongue0;
	LastJawRaise = Jaw - Jaw0;
}

void FAnimNode_CCGPFaceGuard::GatherDebugData(FNodeDebugData& DebugData)
{
	DebugData.AddDebugItem(FString::Printf(TEXT("CCGP Face Guard (tongueOut %.2f, jawOpen raised by %.2f)"), LastTongue,
		LastJawRaise));
	Source.GatherDebugData(DebugData.BranchFlow(1.f));
}
