#include "AnimGraphNode_CCGPFaceGuard.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimGraphNode_CCGPFaceGuard)

#define LOCTEXT_NAMESPACE "CCGPTools"

FText UAnimGraphNode_CCGPFaceGuard::GetNodeTitle(ENodeTitleType::Type TitleType) const
{
	return LOCTEXT("FaceGuardTitle", "CCGP Face Guard");
}

FText UAnimGraphNode_CCGPFaceGuard::GetTooltipText() const
{
	return LOCTEXT("FaceGuardTooltip", "Keeps the ARKit expression curves within what the CCGP morph targets show without the face crossing itself (tongueOut in two stages with the jaw opened for it, mouthClose capped by jawOpen, funnel + pucker capped)");
}

FString UAnimGraphNode_CCGPFaceGuard::GetNodeCategory() const
{
	return TEXT("CCGP");
}

FLinearColor UAnimGraphNode_CCGPFaceGuard::GetNodeTitleColor() const
{
	return FLinearColor(0.55f, 0.35f, 0.2f);
}

#undef LOCTEXT_NAMESPACE
