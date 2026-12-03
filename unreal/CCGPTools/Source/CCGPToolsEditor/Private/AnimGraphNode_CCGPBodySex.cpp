#include "AnimGraphNode_CCGPBodySex.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimGraphNode_CCGPBodySex)

#define LOCTEXT_NAMESPACE "CCGPTools"

FText UAnimGraphNode_CCGPBodySex::GetNodeTitle(ENodeTitleType::Type TitleType) const
{
	return LOCTEXT("BodySexTitle", "CCGP Body Sex");
}

FText UAnimGraphNode_CCGPBodySex::GetTooltipText() const
{
	return LOCTEXT("BodySexTooltip", "Moves the joints with the Body_Sex morph target (male -> female joint positions)");
}

FString UAnimGraphNode_CCGPBodySex::GetNodeCategory() const
{
	return TEXT("CCGP");
}

FLinearColor UAnimGraphNode_CCGPBodySex::GetNodeTitleColor() const
{
	return FLinearColor(0.2f, 0.55f, 0.4f);
}

#undef LOCTEXT_NAMESPACE
