#include "BlueprintEditor.h"
#include "CCGPScreenshot.h"
#include "BlueprintEditorModule.h"
#include "BlueprintEditorTabs.h"
#include "Containers/Ticker.h"
#include "Editor.h"
#include "UnrealEdGlobals.h"
#include "Editor/UnrealEdEngine.h"
#include "Misc/CoreDelegates.h"
#include "Engine/Blueprint.h"
#include "Engine/Selection.h"
#include "GameFramework/Actor.h"
#include "LevelEditor.h"
#include "PropertyEditorModule.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"
#include "WorkspaceMenuStructure.h"
#include "WorkspaceMenuStructureModule.h"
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

/*
 * The CCGP tab of the level editor: the selected CCGP characters' CCGP variables (instances of blueprints with CCGP /
 * CCGP|... variables) get their own tab, next to the level Details, and the Details panels no longer show them.
 */
namespace CCGPLevelTab
{
	using CCGPTab::IsCCGPCategory;

	const FName TabId(TEXT("CCGPLevelParameters"));

	/** A CCGP variable of a blueprint class (its top-level property's category; native CCGP properties stay) */
	bool IsCCGPBlueprintProperty(const FProperty* Property)
	{
		const UClass* Owner = Property ? Property->GetOwnerClass() : nullptr;
		return Owner && Cast<UBlueprint>(Owner->ClassGeneratedBy) && IsCCGPCategory(Property->GetMetaData(TEXT("Category")));
	}

	bool IsCCGPBlueprintProperty(const FPropertyAndParent& PropertyAndParent)
	{
		return IsCCGPBlueprintProperty(PropertyAndParent.ParentProperties.Num() ? PropertyAndParent.ParentProperties.Last() : &PropertyAndParent.Property);
	}

	bool HasCCGPVariables(const UClass* Class)
	{
		for (TFieldIterator<FProperty> It(Class); It; ++It)
		{
			if (IsCCGPBlueprintProperty(*It))
			{
				return true;
			}
		}
		return false;
	}

	/** Hides the CCGP variables from the level editor's Details panels (on top of their own filters); once per view */
	void HideFromLevelDetails()
	{
		static TArray<TWeakPtr<IDetailsView>> Done;
		Done.RemoveAll([](const TWeakPtr<IDetailsView>& View) { return !View.IsValid(); });
		FPropertyEditorModule& PropertyEditor = FModuleManager::LoadModuleChecked<FPropertyEditorModule>("PropertyEditor");
		const FName Ids[] = { LevelEditorTabIds::LevelEditorSelectionDetails, LevelEditorTabIds::LevelEditorSelectionDetails2,
			LevelEditorTabIds::LevelEditorSelectionDetails3, LevelEditorTabIds::LevelEditorSelectionDetails4 };
		for (const FName Id : Ids)
		{
			TSharedPtr<IDetailsView> View = PropertyEditor.FindDetailView(Id);
			if (!View.IsValid() || Done.ContainsByPredicate([&View](const TWeakPtr<IDetailsView>& D) { return D.Pin() == View; }))
			{
				continue;
			}
			Done.Add(View);
			const FIsPropertyVisible OldProperty = View->GetIsPropertyVisibleDelegate();
			View->SetIsPropertyVisibleDelegate(FIsPropertyVisible::CreateLambda([OldProperty](const FPropertyAndParent& PropertyAndParent)
			{
				return (!OldProperty.IsBound() || OldProperty.Execute(PropertyAndParent)) && !IsCCGPBlueprintProperty(PropertyAndParent);
			}));
			// The CCGP|... groups' header rows
			const FIsCustomRowVisible OldRow = View->GetIsCustomRowVisibleDelegate();
			View->SetIsCustomRowVisibleDelegate(FIsCustomRowVisible::CreateLambda([OldRow](FName RowName, FName ParentName)
			{
				return (!OldRow.IsBound() || OldRow.Execute(RowName, ParentName)) && !IsCCGPCategory(ParentName.ToString());
			}));
			View->ForceRefresh();
		}
	}

	/** The selected CCGP characters' CCGP variables */
	class SParameters : public SCompoundWidget
	{
	public:
		SLATE_BEGIN_ARGS(SParameters) {}
		SLATE_END_ARGS()

		void Construct(const FArguments&)
		{
			FDetailsViewArgs Args;
			Args.bUpdatesFromSelection = false;
			Args.bLockable = false;
			Args.bAllowFavoriteSystem = false;
			Args.NameAreaSettings = FDetailsViewArgs::ObjectsUseNameArea;
			Args.NotifyHook = GUnrealEd;
			Args.ViewIdentifier = TabId;
			Args.DefaultsOnlyVisibility = EEditDefaultsOnlyNodeVisibility::Hide;
			View = FModuleManager::LoadModuleChecked<FPropertyEditorModule>("PropertyEditor").CreateDetailView(Args);
			View->SetIsPropertyVisibleDelegate(FIsPropertyVisible::CreateLambda([](const FPropertyAndParent& PropertyAndParent)
			{
				return !PropertyAndParent.Property.HasAllPropertyFlags(CPF_DisableEditOnInstance) && IsCCGPBlueprintProperty(PropertyAndParent);
			}));
			// Rows that customizations add (Transform, Materials...) are not properties: keep only the CCGP ones
			View->SetIsCustomRowVisibleDelegate(FIsCustomRowVisible::CreateLambda([](FName RowName, FName ParentName)
			{
				return IsCCGPCategory(ParentName.ToString());
			}));

			ChildSlot
			[
				SNew(SOverlay)
				+ SOverlay::Slot()
				[
					View.ToSharedRef()
				]
				+ SOverlay::Slot()
				.HAlign(HAlign_Center)
				.VAlign(VAlign_Center)
				[
					SNew(STextBlock)
					.Text(LOCTEXT("SelectCharacter", "Select a CCGP character to view its CCGP settings."))
					.Visibility_Lambda([this] { return bHasCharacters ? EVisibility::Collapsed : EVisibility::HitTestInvisible; })
				]
			];

			USelection::SelectionChangedEvent.AddSP(this, &SParameters::OnSelectionChanged);
			USelection::SelectObjectEvent.AddSP(this, &SParameters::OnSelectionChanged);
			USelection::SelectNoneEvent.AddSP(this, &SParameters::Refresh);
			FCoreUObjectDelegates::OnObjectsReinstanced.AddSP(this, &SParameters::OnObjectsReinstanced);
			Refresh();
		}

		virtual ~SParameters() override
		{
			USelection::SelectionChangedEvent.RemoveAll(this);
			USelection::SelectObjectEvent.RemoveAll(this);
			USelection::SelectNoneEvent.RemoveAll(this);
			FCoreUObjectDelegates::OnObjectsReinstanced.RemoveAll(this);
		}

	private:
		void OnSelectionChanged(UObject*) { Refresh(); }
		void OnObjectsReinstanced(const FCoreUObjectDelegates::FReplacementObjectMap&) { Refresh(); }

		void Refresh()
		{
			HideFromLevelDetails();
			TArray<UObject*> Characters;
			if (GEditor)
			{
				for (FSelectionIterator It(GEditor->GetSelectedActorIterator()); It; ++It)
				{
					AActor* Actor = Cast<AActor>(*It);
					if (Actor && HasCCGPVariables(Actor->GetClass()))
					{
						Characters.Add(Actor);
					}
				}
			}
			bHasCharacters = Characters.Num() > 0;
			View->SetObjects(Characters);
		}

		TSharedPtr<IDetailsView> View;
		bool bHasCharacters = false;
	};

	void RegisterTab(TSharedPtr<FTabManager> TabManager)
	{
		if (!TabManager.IsValid())
		{
			return;
		}
		TabManager->RegisterTabSpawner(TabId, FOnSpawnTab::CreateLambda([](const FSpawnTabArgs&)
			{
				return SNew(SDockTab).TabRole(ETabRole::PanelTab)[SNew(SParameters)];
			}))
			.SetDisplayName(LOCTEXT("TabLabel", "CCGP"))
			.SetTooltipText(LOCTEXT("LevelTabTooltip", "The selected CCGP characters' CCGP settings"))
			.SetGroup(WorkspaceMenu::GetMenuStructure().GetLevelEditorCategory())
			.SetIcon(FSlateIcon(FAppStyle::GetAppStyleSetName(), "LevelEditor.Tabs.Details"));

		// After the layout is restored (next tick): open the tab next to Details if it is not open
		TWeakPtr<FTabManager> WeakTabManager = TabManager;
		FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([WeakTabManager](float)
		{
			TSharedPtr<FTabManager> Tabs = WeakTabManager.Pin();
			if (!Tabs.IsValid())
			{
				return false;
			}
			HideFromLevelDetails();
			if (Tabs->FindExistingLiveTab(FTabId(TabId)).IsValid())
			{
				return false;
			}
			TSharedPtr<SDockTab> Details = Tabs->FindExistingLiveTab(FTabId(LevelEditorTabIds::LevelEditorSelectionDetails));
			if (!Details.IsValid())
			{
				return false;
			}
			TSharedRef<SDockTab> Tab = SNew(SDockTab)
				.TabRole(ETabRole::PanelTab)
				.Label(LOCTEXT("TabLabel", "CCGP"))
				.ToolTipText(LOCTEXT("LevelTabTooltip", "The selected CCGP characters' CCGP settings"))
				[
					SNew(SParameters)
				];
			Tabs->InsertNewDocumentTab(TabId, FTabManager::FLiveTabSearch(LevelEditorTabIds::LevelEditorSelectionDetails), Tab);
			Details->ActivateInParent(ETabActivationCause::SetDirectly);
			UE_LOG(LogTemp, Log, TEXT("CCGP: opened the CCGP tab next to the level Details"));
			return false;
		}));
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
		CCGPScreenshot::Unregister();
		if (FBlueprintEditorModule* Kismet = FModuleManager::GetModulePtr<FBlueprintEditorModule>("Kismet"))
		{
			Kismet->OnRegisterTabsForEditor().Remove(RegisterTabsHandle);
		}
		if (FLevelEditorModule* LevelEditor = FModuleManager::GetModulePtr<FLevelEditorModule>("LevelEditor"))
		{
			LevelEditor->OnRegisterTabs().Remove(LevelTabsHandle);
			if (TSharedPtr<FTabManager> Tabs = LevelEditor->GetLevelEditorTabManager())
			{
				Tabs->UnregisterTabSpawner(CCGPLevelTab::TabId);
			}
		}
	}

private:
	void Register()
	{
		if (!GEditor || RegisterTabsHandle.IsValid())
		{
			return;
		}
		CCGPScreenshot::Register();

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
		// The level editor's CCGP tab (registered again whenever the level editor's tab manager is made)
		FLevelEditorModule& LevelEditor = FModuleManager::LoadModuleChecked<FLevelEditorModule>("LevelEditor");
		LevelTabsHandle = LevelEditor.OnRegisterTabs().AddStatic(&CCGPLevelTab::RegisterTab);
		if (TSharedPtr<FTabManager> Tabs = LevelEditor.GetLevelEditorTabManager())
		{
			CCGPLevelTab::RegisterTab(Tabs);
		}
	}

	FDelegateHandle PostEngineInitHandle;
	FDelegateHandle RegisterTabsHandle;
	FDelegateHandle LevelTabsHandle;
};

IMPLEMENT_MODULE(FCCGPToolsEditorModule, CCGPToolsEditor)

#undef LOCTEXT_NAMESPACE
