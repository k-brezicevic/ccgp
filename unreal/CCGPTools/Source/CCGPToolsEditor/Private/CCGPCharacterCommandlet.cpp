#include "CCGPCharacterCommandlet.h"

#include "CCGPFunctionLibrary.h"
#include "Components/SkeletalMeshComponent.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/Blueprint.h"
#include "Engine/SCS_Node.h"
#include "Engine/SimpleConstructionScript.h"
#include "Engine/SkeletalMesh.h"
#include "FileHelpers.h"
#include "GameFramework/Character.h"
#include "Animation/MeshDeformer.h"
#include "CCGPGroomComponent.h"
#include "GroomComponent.h"
#include "GeometryCollection/ManagedArrayCollection.h"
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
};

/** the expressions map variable (expression name -> value), set through CCGP Set Expressions (the morph targets and
 *  the head's wrinkle maps) */
const FName ExpressionsVar(TEXT("Expressions"));

/** the hair: the Hair groom component (attached to Mesh) and the variables CCGP Set Hair takes (its pins' names);
 *  Enum: a menu (else a number, Min-Max) */
const FName HairComp(TEXT("Hair"));
const FName HairSetVar(TEXT("HairSet"));
const TCHAR* HairSetPath = TEXT("/Game/CCGP/Hair/DA_CCGP_Hair.DA_CCGP_Hair");
struct FHairVar
{
	FName Name;
	UEnum* Enum;
	float Min, Max;
	FString Default;
	const TCHAR* Tooltip;
};
TArray<FHairVar> HairVars()
{
	return {
		{TEXT("HairStyle"), StaticEnum<ECCGPHairStyle>(), 0.f, 0.f, TEXT("LongParted"), TEXT("Hair style (the groom; DA_CCGP_Hair has one per style for SKM_CCGP_Base and SKM_CCGP_Female)")},
		{TEXT("HairLength"), nullptr, 0.f, 60.f, TEXT("60.0"), TEXT("Hair length, cm, 0-60: each strand is cut to this / 60 of its length (the groom's Hair Length Scale; 60: the style as imported)")},
		{TEXT("HairColor"), StaticEnum<ECCGPHairColor>(), 0.f, 0.f, TEXT("Custom"), TEXT("Hair colour: a preset, or Custom (Hair Melanin, Hair Redness)")},
		{TEXT("HairMelanin"), nullptr, 0.f, 1.f, TEXT("0.62"), TEXT("Custom hair colour: pigment, 0 white / blond to 1 black")},
		{TEXT("HairRedness"), nullptr, 0.f, 1.f, TEXT("0.35"), TEXT("Custom hair colour: the share of red pigment (pheomelanin)")},
		{TEXT("HairLockColor"), StaticEnum<ECCGPLockColor>(), 0.f, 0.f, TEXT("Blond"), TEXT("The colour of the locks")},
		{TEXT("HairLocks"), nullptr, 0.f, 1.f, TEXT("0.0"), TEXT("How much of the hair is in Hair Lock Color locks")},
		{TEXT("HairTips"), nullptr, 0.f, 1.f, TEXT("0.0"), TEXT("Lighter tips")},
	};
}

bool IsOurVar(FName Name)
{
	return Name == TEXT("Mesh") || Name == ExpressionsVar || Name == HairComp || Name == HairSetVar
		|| Vars.ContainsByPredicate([Name](const FVarSpec& V) { return V.Name == Name; })
		|| HairVars().ContainsByPredicate([Name](const FHairVar& V) { return V.Name == Name; });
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
 *  MeshPin / ValuePin: the pins Mesh and Var go to (a member function's target by default); Pin may be null; Var
 *  None: no variable. */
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
	UK2Node_VariableGet* GetVar = nullptr;
	if (!Var.IsNone())
	{
		FGraphNodeCreator<UK2Node_VariableGet> VarCreator(*Graph);
		GetVar = VarCreator.CreateNode();
		GetVar->VariableReference.SetSelfMember(Var);
		GetVar->NodePosX = X;
		GetVar->NodePosY = Y + 220;
		VarCreator.Finalize();
	}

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
	if (GetVar)
	{
		bOk &= Link(Schema, GetVar->FindPin(Var), Call->FindPin(ValuePin));
	}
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

/** Hair -> CCGP Set Hair(HairSet, HairStyle, HairColor, ...), spliced into the exec chain after Then */
bool InsertSetHair(UEdGraph* Graph, UEdGraphPin*& Then, UFunction* SetHair, int32 X, int32 Y)
{
	const UEdGraphSchema_K2* Schema = GetDefault<UEdGraphSchema_K2>();
	FGraphNodeCreator<UK2Node_CallFunction> CallCreator(*Graph);
	UK2Node_CallFunction* Call = CallCreator.CreateNode();
	Call->SetFromFunction(SetHair);
	Call->NodePosX = X + 300;
	Call->NodePosY = Y;
	CallCreator.Finalize();
	TArray<FName> Names = {HairComp, HairSetVar};
	for (const FHairVar& V : HairVars())
	{
		Names.Add(V.Name);
	}
	Names.Add(TEXT("BodySex"));   // the hair follows it (the mesh's Body_Sex deformer)
	bool bOk = true;
	for (int32 i = 0; i < Names.Num(); ++i)
	{
		FGraphNodeCreator<UK2Node_VariableGet> VarCreator(*Graph);
		UK2Node_VariableGet* Get = VarCreator.CreateNode();
		Get->VariableReference.SetSelfMember(Names[i]);
		Get->NodePosX = X;
		Get->NodePosY = Y + 120 + 80 * i;
		VarCreator.Finalize();
		bOk &= Link(Schema, Get->FindPin(Names[i]), Call->FindPin(Names[i]));
	}
	TArray<UEdGraphPin*> After = Then ? Then->LinkedTo : TArray<UEdGraphPin*>();
	if (Then)
	{
		Then->BreakAllPinLinks();
	}
	bOk &= Link(Schema, Then, Call->GetExecPin());
	for (UEdGraphPin* T : After)
	{
		bOk &= Link(Schema, Call->GetThenPin(), T);
	}
	Then = Call->GetThenPin();
	return bOk;
}

/** after Start: [Mesh -> Set Update Animation In Editor(true)] -> Mesh -> Set Morph Target(<morph>, <var>) for each
 *  morph variable -> CCGP Set Expressions(Expressions) -> Set Custom Primitive Data Float(i, <var i>) for each material
 *  variable */
bool AddCalls(UEdGraph* Graph, UEdGraphNode* Start, UFunction* SetMorph, UFunction* SetData, UFunction* SetExpr, UFunction* SetHair,
	UFunction* SetAnimInEditor = nullptr)
{
	UEdGraphPin* Then = Start->FindPin(UEdGraphSchema_K2::PN_Then);
	int32 X = Start->NodePosX - 300;
	bool bOk = true;
	if (SetAnimInEditor)
	{
		X += 600;
		bOk &= InsertCall(Graph, Then, SetAnimInEditor, TEXT("NewUpdateState"), TEXT("true"), NAME_None, X, Start->NodePosY);
	}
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
	if (SetHair)
	{
		X += 600;
		bOk &= InsertSetHair(Graph, Then, SetHair, X, Start->NodePosY);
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

	// BodySex, BodyHeight, BodyHeavy, BodyThin, BodyMuscle, Melanin, Haemoglobin variables (instance editable)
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

	// the hair (CCGPSetup's grooms, DA_CCGP_Hair; -NoHair: none): a Hair groom component attached to Mesh, its
	// variables (HairSet, HairStyle, HairColor, ...), CCGP Set Hair in the Construction Script
	UCCGPHairSet* HairSet = FParse::Param(*Params, TEXT("NoHair")) ? nullptr : LoadObject<UCCGPHairSet>(nullptr, HairSetPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
	if (!HairSet)
	{
		UE_LOG(LogCCGPCharacter, Display, TEXT("no hair (%s missing: CCGPSetup with output/grooms, scripts/export_grooms.py)"), HairSetPath);
	}
	else
	{
		USimpleConstructionScript* SCS = BP->SimpleConstructionScript;
		USCS_Node* HairNode = SCS->FindSCSNode(HairComp);
		// a CCGP groom component (it keeps Hair Length and the deformer's Body Sex): an older plain one gets a new
		// template of that class, under the same node and name (as USimpleConstructionScript::CreateNode names it)
		if (HairNode && HairNode->ComponentClass != UCCGPGroomComponent::StaticClass())
		{
			UE_LOG(LogCCGPCharacter, Display, TEXT("Hair: replacing the %s with a CCGPGroomComponent"), *GetNameSafe(HairNode->ComponentClass));
			UActorComponent* Old = HairNode->ComponentTemplate;
			const FString TemplateName = HairComp.ToString() + USimpleConstructionScript::ComponentTemplateNameSuffix;
			UActorComponent* New = NewObject<UActorComponent>(GetTransientPackage(), UCCGPGroomComponent::StaticClass(), NAME_None,
				RF_ArchetypeObject | RF_Transactional | RF_Public);
			if (Old)
			{
				Old->Rename(nullptr, GetTransientPackage(), REN_DoNotDirty | REN_DontCreateRedirectors | REN_AllowPackageLinkerMismatch);
			}
			New->Rename(*TemplateName, BP->GeneratedClass, REN_DoNotDirty | REN_DontCreateRedirectors | REN_AllowPackageLinkerMismatch);
			HairNode->Modify();
			HairNode->ComponentClass = UCCGPGroomComponent::StaticClass();
			HairNode->ComponentTemplate = New;
			FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
		}
		if (!HairNode)
		{
			HairNode = SCS->CreateNode(UCCGPGroomComponent::StaticClass(), HairComp);
			SCS->AddNode(HairNode);
		}
		HairNode->SetParent(MeshComp);
		UE_LOG(LogCCGPCharacter, Display, TEXT("Hair attached to %s (native %d), mesh component %s"), *HairNode->ParentComponentOrVariableName.ToString(),
			HairNode->bIsParentComponentNative, *MeshComp->GetName());
		UGroomComponent* HairTemplate = CastChecked<UGroomComponent>(HairNode->ComponentTemplate);
		const FCCGPHairMesh* Entry = HairSet->Meshes.FindByPredicate([Base](const FCCGPHairMesh& E) { return E.Mesh == Base; });
		// Body Sex: the deformer, and its offsets on every groom (the dataflow rest collection, saved with the groom)
		int32 WithOffsets = 0;
		for (const UGroomAsset* G : Entry ? Entry->Grooms : TArray<TObjectPtr<UGroomAsset>>())
		{
			const FManagedArrayCollection* Coll = G ? G->GetDataflowSettings().GetRestCollection() : nullptr;
			WithOffsets += Coll && Coll->HasAttribute(TEXT("SexOffset"), TEXT("StrandsPoints")) ? 1 : 0;
		}
		UE_LOG(LogCCGPCharacter, Display, TEXT("hair: %d grooms for SKM_CCGP_Base, %d with Body Sex offsets, deformer %s"),
			Entry ? Entry->Grooms.Num() : 0, WithOffsets, *(Entry ? GetNameSafe(Entry->Deformer) : FString(TEXT("none"))));
		if (Entry && Entry->Grooms.Num() && Entry->Bindings.Num())
		{
			HairTemplate->Modify();
			HairTemplate->GroomAsset = Entry->Grooms[0];
			HairTemplate->BindingAsset = Entry->Bindings[0];
		}
		auto AddVar = [BP](FName Name, const FEdGraphPinType& Type, const FString& Default, const TCHAR* Tooltip)
		{
			if (FBlueprintEditorUtils::FindNewVariableIndex(BP, Name) == INDEX_NONE)
			{
				FBlueprintEditorUtils::AddMemberVariable(BP, Name, Type);
			}
			const int32 VarIndex = FBlueprintEditorUtils::FindNewVariableIndex(BP, Name);
			BP->NewVariables[VarIndex].VarType = Type;
			BP->NewVariables[VarIndex].DefaultValue = Default;
			BP->NewVariables[VarIndex].Category = FText::FromString(TEXT("CCGP|Hair"));
			FBlueprintEditorUtils::SetBlueprintOnlyEditableFlag(BP, Name, false);
			FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, Name, nullptr, TEXT("tooltip"), Tooltip);
		};
		{
			FEdGraphPinType Type;
			Type.PinCategory = UEdGraphSchema_K2::PC_Object;
			Type.PinSubCategoryObject = UCCGPHairSet::StaticClass();
			AddVar(HairSetVar, Type, HairSet->GetPathName(), TEXT("The grooms per mesh and style (DA_CCGP_Hair)"));
		}
		for (const FHairVar& V : HairVars())
		{
			FEdGraphPinType Type;
			if (V.Enum)
			{
				Type.PinCategory = UEdGraphSchema_K2::PC_Byte;
				Type.PinSubCategoryObject = V.Enum;
			}
			else
			{
				Type.PinCategory = UEdGraphSchema_K2::PC_Real;
				Type.PinSubCategory = UEdGraphSchema_K2::PC_Double;
			}
			AddVar(V.Name, Type, V.Default, V.Tooltip);
			if (!V.Enum)
			{
				for (const TCHAR* Key : {TEXT("UIMin"), TEXT("ClampMin")})
				{
					FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, V.Name, nullptr, Key, FString::SanitizeFloat(V.Min));
				}
				for (const TCHAR* Key : {TEXT("UIMax"), TEXT("ClampMax")})
				{
					FBlueprintEditorUtils::SetBlueprintVariableMetaData(BP, V.Name, nullptr, Key, FString::SanitizeFloat(V.Max));
				}
			}
		}
		// the Hair component's variable on the skeleton class, for its get nodes
		FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
	}

	// Construction Script (editor preview) and Event BeginPlay (in game; the engine flags Set Morph Target as
	// unsafe during construction): Mesh -> Set Morph Target(Body_Sex, BodySex), (Body_Height, BodyHeight), ... -> CCGP
	// Set Expressions(Expressions) -> Set
	// Custom Primitive Data Float (0 BodySex, 1 Melanin, 2 Haemoglobin: read by M_CCGP_Skin)
	UFunction* SetMorph = USkeletalMeshComponent::StaticClass()->FindFunctionByName(TEXT("SetMorphTarget"));
	UFunction* SetData = UPrimitiveComponent::StaticClass()->FindFunctionByName(TEXT("SetCustomPrimitiveDataFloat"));
	UFunction* SetExpr = UCCGPFunctionLibrary::StaticClass()->FindFunctionByName(GET_FUNCTION_NAME_CHECKED(UCCGPFunctionLibrary, SetExpressions));
	UFunction* SetHair = UCCGPFunctionLibrary::StaticClass()->FindFunctionByName(GET_FUNCTION_NAME_CHECKED(UCCGPFunctionLibrary, SetHair));
	// Construction Script only: Mesh -> Set Update Animation In Editor(true) first. The morph targets set there (and
	// the Body Joints anim node) only show once the mesh's animation updates, which a character placed in a level does
	// not do in the editor (it stayed male); the Blueprint editor's preview and Play do. Development only.
	UFunction* SetAnimInEditor = USkeletalMeshComponent::StaticClass()->FindFunctionByName(TEXT("SetUpdateAnimationInEditor"));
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
		RemoveOldCalls(G, {SetMorph, SetData, SetExpr, SetHair, SetAnimInEditor});
	}
	RemoveOldCalls(Construction, {SetMorph, SetData, SetExpr, SetHair, SetAnimInEditor});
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
	// CCGP Set Hair: also on BeginPlay (the deformer's BodySex is reset when the groom's resources are made again)
	if (!SetAnimInEditor
		|| !AddCalls(Construction, Entry, SetMorph, SetData, SetExpr, HairSet ? SetHair : nullptr, SetAnimInEditor)
		|| !AddCalls(BeginPlay->GetGraph(), BeginPlay, SetMorph, SetData, SetExpr, HairSet ? SetHair : nullptr))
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
	UE_LOG(LogCCGPCharacter, Display, TEXT("%s: Construction Script (Set Update Animation In Editor) + BeginPlay: Set Morph Target (Body_Sex, Body_Height, Body_Heavy, Body_Thin, Body_Muscle), CCGP Set Expressions (Expressions), Custom Primitive Data 0-2 (BodySex, Melanin, Haemoglobin)%s; %s %s"),
		*Path, HairSet ? TEXT(", CCGP Set Hair (Hair: HairStyle, HairColor, ...)") : TEXT(""), *FString::Join(Parts, TEXT(", ")), bSaved ? TEXT("saved") : TEXT("SAVE FAILED"));
	return bSaved ? 0 : 1;
}
