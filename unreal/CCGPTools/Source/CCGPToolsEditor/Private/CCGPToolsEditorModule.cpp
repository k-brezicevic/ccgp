#include "BlueprintEditor.h"
#include "BlueprintEditorModule.h"
#include "BlueprintEditorTabs.h"
#include "Containers/Ticker.h"
#include "Editor.h"
#include "Misc/CoreDelegates.h"
#include "Engine/Blueprint.h"
#include "Framework/Docking/TabManager.h"
#include "IDetailsView.h"
#include "Modules/ModuleManager.h"
#include "PropertyEditorDelegates.h"
#include "SKismetInspector.h"
#include "Styling/AppStyle.h"
#include "Widgets/Docking/SDockTab.h"
#include "Widgets/SCompoundWidget.h"
#include "WorkflowOrientedApp/WorkflowTabFactory.h"
#include "WorkflowOrientedApp/WorkflowTabManager.h"

#define LOCTEXT_NAMESPACE "CCGPToolsEditor"

/*
 * The CCGP tab of the Blueprint editor: in a blueprint with CCGP variables (category CCGP or CCGP|..., such as
 * BP_ThirdPersonCharacter made by CCGPCharacter) the class defaults of those variables get their own tab, next to
 * Details, and the Details / Class Defaults panels no longer show them.
 */
namespace CCGPTab
{
	const FName TabId(TEXT("CCGPParameters"));

	bool IsCCGPCategory(const FString& Category)
	{
		return Category == TEXT("CCGP") || Category.StartsWith(TEXT("CCGP|"));
	}

	bool HasCCGPVariables(const UBlueprint* Blueprint)
	{
		if (Blueprint)
		{
			for (const FBPVariableDescription& Variable : Blueprint->NewVariables)
			{
				if (IsCCGPCategory(Variable.Category.ToString()))
				{
					return true;
				}
			}
		}
		return false;
	}

	/** A CCGP property of the blueprint's class (its top-level property's category) */
	bool IsCCGPProperty(const FPropertyAndParent& PropertyAndParent, const UBlueprint* Blueprint)
	{
		const FProperty* Top = PropertyAndParent.ParentProperties.Num() ? PropertyAndParent.ParentProperties.Last() : &PropertyAndParent.Property;
		return Blueprint && Top->GetOwnerClass() && Top->GetOwnerClass()->ClassGeneratedBy == Blueprint
			&& IsCCGPCategory(Top->GetMetaData(TEXT("Category")));
	}

	/** Whether the property belongs to the blueprint's class default object (Class Defaults) */
	bool IsOnClassDefaults(const FPropertyAndParent& PropertyAndParent, const UBlueprint* Blueprint)
	{
		for (const TWeakObjectPtr<UObject>& Object : PropertyAndParent.Objects)
		{
			if (Object.IsValid() && Object->HasAnyFlags(RF_ClassDefaultObject) && Object->GetClass()->ClassGeneratedBy == Blueprint)
			{
				return true;
			}
		}
		return false;
	}

	/** The blueprint's class defaults, only the CCGP variables; follows recompiles (a new class default object) */
	class SParameters : public SCompoundWidget
	{
	public:
		SLATE_BEGIN_ARGS(SParameters) {}
		SLATE_END_ARGS()

		void Construct(const FArguments&, TSharedPtr<FBlueprintEditor> InEditor)
		{
			Blueprint = InEditor.IsValid() ? InEditor->GetBlueprintObj() : nullptr;
			Inspector = SNew(SKismetInspector)
				.Kismet2(InEditor)
				.ViewIdentifier(TabId)
				.HideNameArea(true)
				.ShowTitleArea(false);
			TWeakPtr<SKismetInspector> WeakInspector = Inspector;
			TWeakObjectPtr<UBlueprint> WeakBlueprint = Blueprint;
			Inspector->GetPropertyView()->SetIsPropertyVisibleDelegate(FIsPropertyVisible::CreateLambda(
				[WeakInspector, WeakBlueprint](const FPropertyAndParent& PropertyAndParent)
				{
					TSharedPtr<SKismetInspector> Pinned = WeakInspector.Pin();
					return Pinned.IsValid() && Pinned->IsPropertyVisible(PropertyAndParent)
						&& IsCCGPProperty(PropertyAndParent, WeakBlueprint.Get());
				}));
			// Rows that customizations add (Transform, Materials...) are not properties: keep only those in the CCGP
			// categories (such as the CCGP|Hair group)
			Inspector->GetPropertyView()->SetIsCustomRowVisibleDelegate(FIsCustomRowVisible::CreateLambda([](FName RowName, FName ParentName)
			{
				return IsCCGPCategory(ParentName.ToString());
			}));
			ChildSlot[Inspector.ToSharedRef()];

			if (UBlueprint* BP = Blueprint.Get())
			{
				BP->OnCompiled().AddSP(this, &SParameters::OnCompiled);
			}
			Refresh();
		}

		virtual ~SParameters() override
		{
			if (UBlueprint* BP = Blueprint.Get())
			{
				BP->OnCompiled().RemoveAll(this);
			}
		}

	private:
		void OnCompiled(UBlueprint*) { Refresh(); }

		void Refresh()
		{
			UBlueprint* BP = Blueprint.Get();
			if (BP && BP->GeneratedClass)
			{
				SKismetInspector::FShowDetailsOptions Options;
				Options.bForceRefresh = true;
				Options.bShowComponents = false;
				Inspector->ShowDetailsForSingleObject(BP->GeneratedClass->GetDefaultObject(), Options);
			}
		}

		TWeakObjectPtr<UBlueprint> Blueprint;
		TSharedPtr<SKismetInspector> Inspector;
	};

	struct FSummoner : public FWorkflowTabFactory
	{
		FSummoner(TSharedPtr<FBlueprintEditor> InEditor)
			: FWorkflowTabFactory(TabId, InEditor)
			, Editor(InEditor)
		{
			TabLabel = LOCTEXT("TabLabel", "CCGP");
			TabIcon = FSlateIcon(FAppStyle::GetAppStyleSetName(), "LevelEditor.Tabs.Details");
			bIsSingleton = true;
			ViewMenuDescription = LOCTEXT("ViewMenuDescription", "CCGP");
			ViewMenuTooltip = LOCTEXT("ViewMenuTooltip", "The CCGP parameters (the CCGP variables' class defaults)");
		}

		virtual TSharedRef<SWidget> CreateTabBody(const FWorkflowTabSpawnInfo& Info) const override
		{
			return SNew(SParameters, Editor.Pin());
		}

		virtual FText GetTabToolTipText(const FWorkflowTabSpawnInfo& Info) const override
		{
			return ViewMenuTooltip;
		}

		TWeakPtr<FBlueprintEditor> Editor;
	};

	/** Hides the CCGP variables from the editor's Details / Class Defaults (they have their own tab) */
	void HideFromInspector(const TSharedRef<SKismetInspector>& Inspector, UBlueprint* Blueprint)
	{
		TSharedPtr<IDetailsView> View = Inspector->GetPropertyView();
		if (!View.IsValid())
		{
			return;
		}
		TWeakPtr<SKismetInspector> WeakInspector = Inspector;
		TWeakObjectPtr<UBlueprint> WeakBlueprint = Blueprint;
		View->SetIsPropertyVisibleDelegate(FIsPropertyVisible::CreateLambda(
			[WeakInspector, WeakBlueprint](const FPropertyAndParent& PropertyAndParent)
			{
				TSharedPtr<SKismetInspector> Pinned = WeakInspector.Pin();
				if (!Pinned.IsValid() || !Pinned->IsPropertyVisible(PropertyAndParent))
				{
					return false;
				}
				const UBlueprint* BP = WeakBlueprint.Get();
				return !(IsCCGPProperty(PropertyAndParent, BP) && IsOnClassDefaults(PropertyAndParent, BP));
			}));
		// The CCGP|... groups' header rows
		View->SetIsCustomRowVisibleDelegate(FIsCustomRowVisible::CreateLambda([](FName RowName, FName ParentName)
		{
			return !IsCCGPCategory(ParentName.ToString());
		}));
		View->ForceRefresh();
	}

	/** After the editor's layout is up: opens the CCGP tab next to Details if it is not open, hides the variables from
	 *  the other panels */
	void SetUpEditor(TWeakPtr<FBlueprintEditor> WeakEditor)
	{
		TSharedPtr<FBlueprintEditor> Editor = WeakEditor.Pin();
		if (!Editor.IsValid())
		{
			return;
		}
		UBlueprint* Blueprint = Editor->GetBlueprintObj();
		if (!HasCCGPVariables(Blueprint))
		{
			return;
		}
		HideFromInspector(Editor->GetInspector(), Blueprint);
		HideFromInspector(Editor->GetDefaultEditor(), Blueprint);

		TSharedPtr<FTabManager> TabManager = Editor->GetTabManager();
		if (!TabManager.IsValid() || TabManager->FindExistingLiveTab(FTabId(TabId)).IsValid())
		{
			return;
		}
		TSharedPtr<SDockTab> Details = TabManager->FindExistingLiveTab(FTabId(FBlueprintEditorTabs::DetailsID));
		if (!Details.IsValid())
		{
			TabManager->TryInvokeTab(FTabId(TabId));
			return;
		}
		// A tab in Details' tab well (the saved layout of the Blueprint editor does not have it yet)
		TSharedRef<SDockTab> Tab = SNew(SDockTab)
			.TabRole(ETabRole::PanelTab)
			.Label(LOCTEXT("TabLabel", "CCGP"))
			.ToolTipText(LOCTEXT("ViewMenuTooltip", "The CCGP parameters (the CCGP variables' class defaults)"))
			[
				SNew(SParameters, Editor)
			];
		TabManager->InsertNewDocumentTab(TabId, FTabManager::FLiveTabSearch(FBlueprintEditorTabs::DetailsID), Tab);
		Details->ActivateInParent(ETabActivationCause::SetDirectly);
		UE_LOG(LogTemp, Log, TEXT("CCGP: opened the CCGP tab next to Details in %s"), *Blueprint->GetName());
	}
}

class FCCGPToolsEditorModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		// The Blueprint editor module needs GEditor: register after the engine is up
		if (IsRunningCommandlet())
		{
			return;
		}
		if (GEditor)
		{
			Register();
		}
		else
		{
			PostEngineInitHandle = FCoreDelegates::GetOnPostEngineInit().AddRaw(this, &FCCGPToolsEditorModule::Register);
		}
	}

	virtual void ShutdownModule() override
	{
		FCoreDelegates::GetOnPostEngineInit().Remove(PostEngineInitHandle);
		if (FBlueprintEditorModule* Kismet = FModuleManager::GetModulePtr<FBlueprintEditorModule>("Kismet"))
		{
			Kismet->OnRegisterTabsForEditor().Remove(RegisterTabsHandle);
		}
	}

private:
	void Register()
	{
		if (!GEditor || RegisterTabsHandle.IsValid())
		{
			return;
		}
		FBlueprintEditorModule& Kismet = FModuleManager::LoadModuleChecked<FBlueprintEditorModule>("Kismet");
		RegisterTabsHandle = Kismet.OnRegisterTabsForEditor().AddLambda(
			[](FWorkflowAllowedTabSet& TabFactories, FName ModeName, TSharedPtr<FBlueprintEditor> Editor)
			{
				if (!Editor.IsValid() || !CCGPTab::HasCCGPVariables(Editor->GetBlueprintObj()))
				{
					return;
				}
				TabFactories.RegisterFactory(MakeShared<CCGPTab::FSummoner>(Editor));
				// The layout is restored after the tabs are registered: set up on the next tick
				TWeakPtr<FBlueprintEditor> WeakEditor = Editor;
				FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([WeakEditor](float)
				{
					CCGPTab::SetUpEditor(WeakEditor);
					return false;
				}));
			});
	}

	FDelegateHandle PostEngineInitHandle;
	FDelegateHandle RegisterTabsHandle;
};

IMPLEMENT_MODULE(FCCGPToolsEditorModule, CCGPToolsEditor)

#undef LOCTEXT_NAMESPACE
