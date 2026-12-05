#include "AnimGraphNode_CCGPBodySex.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimGraphNode_CCGPBodySex)

#define LOCTEXT_NAMESPACE "CCGPTools"

FText UAnimGraphNode_CCGPBodySex::GetNodeTitle(ENodeTitleType::Type TitleType) const
{
	return FText::Format(LOCTEXT("BodyJointsTitle", "CCGP Body Joints ({0})"), FText::FromName(Node.MorphTarget));
}

FText UAnimGraphNode_CCGPBodySex::GetTooltipText() const
{
	return LOCTEXT("BodyJointsTooltip", "Moves the joints with a body morph target (Body_Sex: male -> female joint positions; "
		"Body_Height: the longer / shorter bones), value x offset per bone");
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
