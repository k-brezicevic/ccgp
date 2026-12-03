#include "CCGPCharacterCommandlet.h"

#include "Components/SkeletalMeshComponent.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/Blueprint.h"
#include "Engine/SkeletalMesh.h"
#include "FileHelpers.h"
#include "GameFramework/Character.h"
#include "K2Node_CallFunction.h"
#include "K2Node_Event.h"
#include "K2Node_FunctionEntry.h"
#include "K2Node_VariableGet.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(CCGPCharacterCommandlet)

DEFINE_LOG_CATEGORY_STATIC(LogCCGPCharacter, Log, All);

namespace
{
const FName VarName(TEXT("BodySex"));
const FName MorphName(TEXT("Body_Sex"));

bool Link(const UEdGraphSchema* Schema, UEdGraphPin* A, UEdGraphPin* B)
{
	if (!A || !B || !Schema->TryCreateConnection(A, B))
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("could not link %s -> %s"), A ? *A->PinName.ToString() : TEXT("?"),
			B ? *B->PinName.ToString() : TEXT("?"));
		return false;
	}
	return true;
}

void RemoveOldCalls(UEdGraph* Graph, UFunction* SetMorph)
{
	// earlier Set Morph Target calls (the exec chain is kept), then variable gets left unconnected
	for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
	{
		UK2Node_CallFunction* Call = Cast<UK2Node_CallFunction>(Node);
		if (Call && Call->GetTargetFunction() == SetMorph)
		{
			UEdGraphPin* In = Call->GetExecPin();
			UEdGraphPin* Out = Call->GetThenPin();
			TArray<UEdGraphPin*> From = In ? In->LinkedTo : TArray<UEdGraphPin*>();
			TArray<UEdGraphPin*> To = Out ? Out->LinkedTo : TArray<UEdGraphPin*>();
			Call->BreakAllNodeLinks();
			for (UEdGraphPin* F : From)
			{
				for (UEdGraphPin* T : To)
				{
					F->MakeLinkTo(T);
				}
			}
			Graph->RemoveNode(Call);
		}
	}
	for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
	{
		UK2Node_VariableGet* Get = Cast<UK2Node_VariableGet>(Node);
		if (Get && (Get->GetVarName() == VarName || Get->GetVarName() == TEXT("Mesh")))
		{
			bool bLinked = false;
			for (UEdGraphPin* Pin : Get->Pins)
			{
				bLinked |= Pin->LinkedTo.Num() > 0;
			}
			if (!bLinked)
			{
				Graph->RemoveNode(Get);
			}
		}
	}
}

/** Mesh -> Set Morph Target(Body_Sex, BodySex), spliced in right after the exec pin of Start */
bool AddSetMorph(UEdGraph* Graph, UEdGraphNode* Start, UFunction* SetMorph)
{
	FGraphNodeCreator<UK2Node_CallFunction> CallCreator(*Graph);
	UK2Node_CallFunction* Call = CallCreator.CreateNode();
	Call->SetFromFunction(SetMorph);
	Call->NodePosX = Start->NodePosX + 450;
	Call->NodePosY = Start->NodePosY;
	CallCreator.Finalize();
	FGraphNodeCreator<UK2Node_VariableGet> MeshCreator(*Graph);
	UK2Node_VariableGet* GetMesh = MeshCreator.CreateNode();
	GetMesh->VariableReference.SetFromField<FProperty>(ACharacter::StaticClass()->FindPropertyByName(TEXT("Mesh")), true);
	GetMesh->NodePosX = Start->NodePosX + 150;
	GetMesh->NodePosY = Start->NodePosY + 120;
	MeshCreator.Finalize();
	FGraphNodeCreator<UK2Node_VariableGet> SexCreator(*Graph);
	UK2Node_VariableGet* GetSex = SexCreator.CreateNode();
	GetSex->VariableReference.SetSelfMember(VarName);
	GetSex->NodePosX = Start->NodePosX + 150;
	GetSex->NodePosY = Start->NodePosY + 220;
	SexCreator.Finalize();

	const UEdGraphSchema_K2* Schema = GetDefault<UEdGraphSchema_K2>();
	UEdGraphPin* Then = Start->FindPin(UEdGraphSchema_K2::PN_Then);
	TArray<UEdGraphPin*> After = Then ? Then->LinkedTo : TArray<UEdGraphPin*>();
	if (Then)
	{
		Then->BreakAllPinLinks();
	}
	bool bOk = Link(Schema, Then, Call->GetExecPin());
	for (UEdGraphPin* T : After)
	{
		bOk &= Link(Schema, Call->GetThenPin(), T);
	}
	bOk &= Link(Schema, GetMesh->FindPin(TEXT("Mesh")), Call->FindPin(UEdGraphSchema_K2::PN_Self));
	bOk &= Link(Schema, GetSex->FindPin(VarName), Call->FindPin(TEXT("Value")));
	Schema->TrySetDefaultValue(*Call->FindPin(TEXT("MorphTargetName")), MorphName.ToString());
	return bOk;
}
}

UCCGPCharacterCommandlet::UCCGPCharacterCommandlet()
{
	IsClient = false;
	IsServer = false;
	IsEditor = true;
	LogToConsole = true;
}

int32 UCCGPCharacterCommandlet::Main(const FString& Params)
{
	FString Path = TEXT("/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter");
	FParse::Value(*Params, TEXT("Blueprint="), Path);
	float BodySex = 1.f;
	FParse::Value(*Params, TEXT("BodySex="), BodySex);
	const FString Name = FPackageName::GetShortName(Path);
	UBlueprint* BP = LoadObject<UBlueprint>(nullptr, *FString::Printf(TEXT("%s.%s"), *Path, *Name));
	USkeletalMesh* Base = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/CCGP/SKM_CCGP_Base.SKM_CCGP_Base"));
	if (!BP || !Base || !BP->GeneratedClass || !BP->GeneratedClass->IsChildOf(ACharacter::StaticClass()))
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("need a Character blueprint at %s and /Game/CCGP/SKM_CCGP_Base"), *Path);
		return 1;
	}
	BP->Modify();

	// mesh asset on the (inherited) Mesh component
	ACharacter* CDO = CastChecked<ACharacter>(BP->GeneratedClass->GetDefaultObject());
	USkeletalMeshComponent* MeshComp = CDO->GetMesh();
	UE_LOG(LogCCGPCharacter, Display, TEXT("Mesh: %s, anim class %s"),
		*GetNameSafe(MeshComp->GetSkeletalMeshAsset()), *GetNameSafe(MeshComp->GetAnimClass()));
	if (MeshComp->GetSkeletalMeshAsset() != Base)
	{
		MeshComp->Modify();
		MeshComp->SetSkeletalMeshAsset(Base);
		UE_LOG(LogCCGPCharacter, Display, TEXT("Mesh set to SKM_CCGP_Base"));
	}

	// BodySex variable
	if (FBlueprintEditorUtils::FindNewVariableIndex(BP, VarName) == INDEX_NONE)
	{
		FEdGraphPinType Type;
		Type.PinCategory = UEdGraphSchema_K2::PC_Real;
		Type.PinSubCategory = UEdGraphSchema_K2::PC_Double;
		FBlueprintEditorUtils::AddMemberVariable(BP, VarName, Type);
	}
	const int32 VarIndex = FBlueprintEditorUtils::FindNewVariableIndex(BP, VarName);
	BP->NewVariables[VarIndex].DefaultValue = FString::SanitizeFloat(BodySex);
	BP->NewVariables[VarIndex].Category = FText::FromString(TEXT("CCGP"));
	FBlueprintEditorUtils::SetBlueprintOnlyEditableFlag(BP, VarName, false);
	for (const TCHAR* Key : {TEXT("UIMin"), TEXT("ClampMin")})
	{
		FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, VarName, nullptr, Key, TEXT("0"));
	}
	for (const TCHAR* Key : {TEXT("UIMax"), TEXT("ClampMax")})
	{
		FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, VarName, nullptr, Key, TEXT("1"));
	}
	FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, VarName, nullptr, TEXT("tooltip"),
		TEXT("Body_Sex morph target: 0 male, 1 female (the joints follow)"));

	// Construction Script (editor preview) and Event BeginPlay (in game; the engine flags Set Morph Target as
	// unsafe during construction): Mesh -> Set Morph Target(Body_Sex, BodySex)
	UFunction* SetMorph = USkeletalMeshComponent::StaticClass()->FindFunctionByName(TEXT("SetMorphTarget"));
	UEdGraph* Construction = FBlueprintEditorUtils::FindUserConstructionScript(BP);
	UEdGraph* EventGraph = FBlueprintEditorUtils::FindEventGraph(BP);
	if (!Construction || !EventGraph)
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("no Construction Script / Event Graph"));
		return 1;
	}
	UK2Node_FunctionEntry* Entry = nullptr;
	for (UEdGraphNode* Node : Construction->Nodes)
	{
		if (UK2Node_FunctionEntry* E = Cast<UK2Node_FunctionEntry>(Node))
		{
			Entry = E;
		}
	}
	for (UEdGraph* G : BP->UbergraphPages)
	{
		RemoveOldCalls(G, SetMorph);
	}
	RemoveOldCalls(Construction, SetMorph);
	UK2Node_Event* BeginPlay = FBlueprintEditorUtils::FindOverrideForFunction(BP, AActor::StaticClass(), TEXT("ReceiveBeginPlay"));
	if (!BeginPlay)
	{
		int32 PosY = 0;
		BeginPlay = FKismetEditorUtilities::AddDefaultEventNode(BP, EventGraph, TEXT("ReceiveBeginPlay"), AActor::StaticClass(), PosY);
	}
	if (!Entry || !BeginPlay)
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("no Construction Script entry / BeginPlay node"));
		return 1;
	}
	BeginPlay->SetEnabledState(ENodeEnabledState::Enabled, false);
	if (!AddSetMorph(Construction, Entry, SetMorph) || !AddSetMorph(BeginPlay->GetGraph(), BeginPlay, SetMorph))
	{
		return 1;
	}

	FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
	FKismetEditorUtilities::CompileBlueprint(BP);
	if (BP->Status == BS_Error)
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("%s failed to compile"), *Path);
		return 1;
	}
	// the mesh asset again on the recompiled class default object (compiling can rebuild it)
	ACharacter* NewCDO = CastChecked<ACharacter>(BP->GeneratedClass->GetDefaultObject());
	if (NewCDO->GetMesh()->GetSkeletalMeshAsset() != Base)
	{
		NewCDO->GetMesh()->SetSkeletalMeshAsset(Base);
	}
	const bool bSaved = UEditorLoadingAndSavingUtils::SavePackages({BP->GetPackage()}, false);
	UE_LOG(LogCCGPCharacter, Display, TEXT("%s: Construction Script + BeginPlay: Mesh -> Set Morph Target(%s, BodySex = %.2f) %s"),
		*Path, *MorphName.ToString(), BodySex, bSaved ? TEXT("saved") : TEXT("SAVE FAILED"));
	return bSaved ? 0 : 1;
}
