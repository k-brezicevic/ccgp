#include "CCGPCharacterCommandlet.h"

#include "CCGPFunctionLibrary.h"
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
/** the blueprint's CCGP variables; Morph: the morph target it sets (or none); DataIndex: the skin material's Custom
 *  Primitive Data slot (M_CCGP_Skin; -1: none) */
struct FVarSpec
{
	FName Name;
	float Min, Max, Default;
	const TCHAR* Morph;
	int32 DataIndex;
	const TCHAR* Tooltip;
};
TArray<FVarSpec> Vars = {
	{TEXT("BodySex"), 0.f, 1.f, 1.f, TEXT("Body_Sex"), 0, TEXT("Body_Sex morph target: 0 male, 1 female (the joints and the skin textures follow)")},
	{TEXT("BodyHeight"), -1.f, 1.f, 0.f, TEXT("Body_Height"), -1, TEXT("Body_Height morph target: -1 shorter, +1 taller (about 8%; the joints follow)")},
	{TEXT("BodyHeavy"), 0.f, 1.f, 0.f, TEXT("Body_Heavy"), -1, TEXT("Body_Heavy morph target: more body fat")},
	{TEXT("BodyThin"), 0.f, 1.f, 0.f, TEXT("Body_Thin"), -1, TEXT("Body_Thin morph target: less body fat")},
	{TEXT("BodyMuscle"), 0.f, 1.f, 0.f, TEXT("Body_Muscle"), -1, TEXT("Body_Muscle morph target: larger muscles")},
	{TEXT("Melanin"), -1.f, 4.f, 0.f, nullptr, 1, TEXT("Skin pigment: + darker / browner (1 tan, 2 brown, 4 dark brown), - lighter; 0 = as photographed")},
	{TEXT("Haemoglobin"), -0.5f, 0.5f, 0.f, nullptr, 2, TEXT("Blood in the skin: + redder, - paler; 0 = as photographed")},
	{TEXT("HairLength"), 0.f, 28.f, 0.f, nullptr, 3, TEXT("Hair length in cm (the hair cards); 0 = the buzz cut of the photos")},
	{TEXT("HairDensity"), 0.f, 1.f, 1.f, nullptr, 4, TEXT("Hair density: lower thins the hair cards evenly")},
	{TEXT("Baldness"), 0.f, 1.f, 0.f, nullptr, 5, TEXT("Pattern baldness: male temples and crown (a horseshoe stays), female thinning on top")},
	{TEXT("HairCurl"), 0.f, 1.f, 0.f, TEXT("Hair_Curl"), 6, TEXT("Hair_Curl morph target (waves, volume) and the curly strand texture")},
};

/** the expressions map variable (expression name -> value), set through CCGP Set Expressions (the morph targets and
 *  the head's wrinkle maps) */
const FName ExpressionsVar(TEXT("Expressions"));

bool IsOurVar(FName Name)
{
	return Name == TEXT("Mesh") || Name == ExpressionsVar || Vars.ContainsByPredicate([Name](const FVarSpec& V) { return V.Name == Name; });
}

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

void RemoveOldCalls(UEdGraph* Graph, const TArray<UFunction*>& Functions)
{
	// earlier calls made by this commandlet (the exec chain is kept), then variable gets left unconnected
	for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
	{
		UK2Node_CallFunction* Call = Cast<UK2Node_CallFunction>(Node);
		if (Call && Functions.Contains(Call->GetTargetFunction()))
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
		if (Get && IsOurVar(Get->GetVarName()))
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

/** Mesh -> Function(Pin = Default, Value = Var), spliced into the exec chain after Then; Then becomes its then pin.
 *  MeshPin / ValuePin: the pins Mesh and Var go to (a member function's target by default); Pin may be null. */
bool InsertCall(UEdGraph* Graph, UEdGraphPin*& Then, UFunction* Function, const TCHAR* Pin, const FString& Default,
	FName Var, int32 X, int32 Y, FName MeshPin = UEdGraphSchema_K2::PN_Self, FName ValuePin = TEXT("Value"))
{
	FGraphNodeCreator<UK2Node_CallFunction> CallCreator(*Graph);
	UK2Node_CallFunction* Call = CallCreator.CreateNode();
	Call->SetFromFunction(Function);
	Call->NodePosX = X + 300;
	Call->NodePosY = Y;
	CallCreator.Finalize();
	FGraphNodeCreator<UK2Node_VariableGet> MeshCreator(*Graph);
	UK2Node_VariableGet* GetMesh = MeshCreator.CreateNode();
	GetMesh->VariableReference.SetFromField<FProperty>(ACharacter::StaticClass()->FindPropertyByName(TEXT("Mesh")), true);
	GetMesh->NodePosX = X;
	GetMesh->NodePosY = Y + 120;
	MeshCreator.Finalize();
	FGraphNodeCreator<UK2Node_VariableGet> VarCreator(*Graph);
	UK2Node_VariableGet* GetVar = VarCreator.CreateNode();
	GetVar->VariableReference.SetSelfMember(Var);
	GetVar->NodePosX = X;
	GetVar->NodePosY = Y + 220;
	VarCreator.Finalize();

	const UEdGraphSchema_K2* Schema = GetDefault<UEdGraphSchema_K2>();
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
	bOk &= Link(Schema, GetMesh->FindPin(TEXT("Mesh")), Call->FindPin(MeshPin));
	bOk &= Link(Schema, GetVar->FindPin(Var), Call->FindPin(ValuePin));
	if (!Pin)
	{
		// no default to set
	}
	else if (UEdGraphPin* P = Call->FindPin(Pin))
	{
		Schema->TrySetDefaultValue(*P, Default);
	}
	else
	{
		UE_LOG(LogCCGPCharacter, Error, TEXT("%s has no pin %s"), *Function->GetName(), Pin);
		bOk = false;
	}
	Then = Call->GetThenPin();
	return bOk;
}

/** after Start: Mesh -> Set Morph Target(<morph>, <var>) for each morph variable -> CCGP Set Expressions(Expressions)
 *  -> Set Custom Primitive Data Float(i, <var i>) for each material variable */
bool AddCalls(UEdGraph* Graph, UEdGraphNode* Start, UFunction* SetMorph, UFunction* SetData, UFunction* SetExpr)
{
	UEdGraphPin* Then = Start->FindPin(UEdGraphSchema_K2::PN_Then);
	int32 X = Start->NodePosX - 300;
	bool bOk = true;
	for (const FVarSpec& V : Vars)
	{
		if (V.Morph)
		{
			X += 600;
			bOk &= InsertCall(Graph, Then, SetMorph, TEXT("MorphTargetName"), V.Morph, V.Name, X, Start->NodePosY);
		}
	}
	X += 600;
	bOk &= InsertCall(Graph, Then, SetExpr, nullptr, FString(), ExpressionsVar, X, Start->NodePosY, TEXT("Mesh"), TEXT("Expressions"));
	for (const FVarSpec& V : Vars)
	{
		if (V.DataIndex >= 0)
		{
			X += 600;
			bOk &= InsertCall(Graph, Then, SetData, TEXT("DataIndex"), FString::FromInt(V.DataIndex), V.Name, X, Start->NodePosY);
		}
	}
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
	for (FVarSpec& V : Vars)
	{
		FParse::Value(*Params, *(V.Name.ToString() + TEXT("=")), V.Default);
	}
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

	// BodySex, BodyHeight, BodyHeavy, BodyThin, BodyMuscle, Melanin, Haemoglobin, HairLength, HairDensity, Baldness,
	// HairCurl variables (instance editable)
	for (const FVarSpec& V : Vars)
	{
		if (FBlueprintEditorUtils::FindNewVariableIndex(BP, V.Name) == INDEX_NONE)
		{
			FEdGraphPinType Type;
			Type.PinCategory = UEdGraphSchema_K2::PC_Real;
			Type.PinSubCategory = UEdGraphSchema_K2::PC_Double;
			FBlueprintEditorUtils::AddMemberVariable(BP, V.Name, Type);
		}
		const int32 VarIndex = FBlueprintEditorUtils::FindNewVariableIndex(BP, V.Name);
		BP->NewVariables[VarIndex].DefaultValue = FString::SanitizeFloat(V.Default);
		BP->NewVariables[VarIndex].Category = FText::FromString(TEXT("CCGP"));
		FBlueprintEditorUtils::SetBlueprintOnlyEditableFlag(BP, V.Name, false);
		for (const TCHAR* Key : {TEXT("UIMin"), TEXT("ClampMin")})
		{
			FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, V.Name, nullptr, Key, FString::SanitizeFloat(V.Min));
		}
		for (const TCHAR* Key : {TEXT("UIMax"), TEXT("ClampMax")})
		{
			FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, V.Name, nullptr, Key, FString::SanitizeFloat(V.Max));
		}
		FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, V.Name, nullptr, TEXT("tooltip"), V.Tooltip);
	}
	// Expressions: expression name (ARKit) -> value, instance editable, empty by default
	if (FBlueprintEditorUtils::FindNewVariableIndex(BP, ExpressionsVar) == INDEX_NONE)
	{
		FEdGraphPinType Type;
		Type.PinCategory = UEdGraphSchema_K2::PC_Name;
		Type.ContainerType = EPinContainerType::Map;
		Type.PinValueType.TerminalCategory = UEdGraphSchema_K2::PC_Real;
		Type.PinValueType.TerminalSubCategory = UEdGraphSchema_K2::PC_Double;
		FBlueprintEditorUtils::AddMemberVariable(BP, ExpressionsVar, Type);
	}
	{
		const int32 VarIndex = FBlueprintEditorUtils::FindNewVariableIndex(BP, ExpressionsVar);
		BP->NewVariables[VarIndex].Category = FText::FromString(TEXT("CCGP"));
		FBlueprintEditorUtils::SetBlueprintOnlyEditableFlag(BP, ExpressionsVar, false);
		FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, ExpressionsVar, nullptr, TEXT("tooltip"),
			TEXT("Expression morph targets (ARKit names, e.g. mouthSmileLeft, browInnerUp) -> value 0-1; also weights the head's wrinkle maps"));
	}

	// Construction Script (editor preview) and Event BeginPlay (in game; the engine flags Set Morph Target as
	// unsafe during construction): Mesh -> Set Morph Target(Body_Sex, BodySex), (Body_Height, BodyHeight), ... -> CCGP
	// Set Expressions(Expressions) -> Set
	// Custom Primitive Data Float (0 BodySex, 1 Melanin, 2 Haemoglobin: read by M_CCGP_Skin)
	UFunction* SetMorph = USkeletalMeshComponent::StaticClass()->FindFunctionByName(TEXT("SetMorphTarget"));
	UFunction* SetData = UPrimitiveComponent::StaticClass()->FindFunctionByName(TEXT("SetCustomPrimitiveDataFloat"));
	UFunction* SetExpr = UCCGPFunctionLibrary::StaticClass()->FindFunctionByName(GET_FUNCTION_NAME_CHECKED(UCCGPFunctionLibrary, SetExpressions));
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
		RemoveOldCalls(G, {SetMorph, SetData, SetExpr});
	}
	RemoveOldCalls(Construction, {SetMorph, SetData, SetExpr});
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
	if (!AddCalls(Construction, Entry, SetMorph, SetData, SetExpr) || !AddCalls(BeginPlay->GetGraph(), BeginPlay, SetMorph, SetData, SetExpr))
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
	TArray<FString> Parts;
	for (const FVarSpec& V : Vars)
	{
		Parts.Add(FString::Printf(TEXT("%s = %.2f"), *V.Name.ToString(), V.Default));
	}
	UE_LOG(LogCCGPCharacter, Display, TEXT("%s: Construction Script + BeginPlay: Set Morph Target (Body_Sex, Body_Height, Body_Heavy, Body_Thin, Body_Muscle, Hair_Curl), CCGP Set Expressions (Expressions), Custom Primitive Data 0-6 (BodySex, Melanin, Haemoglobin, HairLength, HairDensity, Baldness, HairCurl); %s %s"),
		*Path, *FString::Join(Parts, TEXT(", ")), bSaved ? TEXT("saved") : TEXT("SAVE FAILED"));
	return bSaved ? 0 : 1;
}
