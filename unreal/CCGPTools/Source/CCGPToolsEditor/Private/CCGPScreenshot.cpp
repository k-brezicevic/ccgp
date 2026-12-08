#include "CCGPScreenshot.h"

#include "Containers/Ticker.h"
#include "Framework/Application/IInputProcessor.h"
#include "Framework/Application/SlateApplication.h"
#include "Framework/Notifications/NotificationManager.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "ImageUtils.h"
#include "Misc/DateTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ToolMenus.h"
#include "Widgets/Notifications/SNotificationList.h"
#include "Widgets/SWindow.h"

#define LOCTEXT_NAMESPACE "CCGPScreenshot"

namespace CCGPScreenshot
{
	FString Directory()
	{
		return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("CCGPScreenshots"));
	}

	/** Saves the window as a PNG; the file, empty on failure */
	FString SaveWindow(const TSharedRef<SWindow>& Window, const FString& Suffix)
	{
		TArray<FColor> Pixels;
		FIntVector Size;
		if (!FSlateApplication::Get().TakeScreenshot(Window, Pixels, Size) || Size.X <= 0 || Size.Y <= 0)
		{
			return FString();
		}
		for (FColor& Pixel : Pixels)
		{
			Pixel.A = 255;
		}
		TArray64<uint8> Png;
		FImageUtils::PNGCompressImageArray(Size.X, Size.Y, TArrayView64<const FColor>(Pixels.GetData(), Pixels.Num()), Png);
		const FString File = Directory() / FString::Printf(TEXT("CCGP_%s%s.png"), *FDateTime::Now().ToString(TEXT("%Y-%m-%d_%H-%M-%S")), *Suffix);
		IFileManager::Get().MakeDirectory(*Directory(), true);
		return FFileHelper::SaveArrayToFile(Png, *File) ? File : FString();
	}

	void Notify(const FText& Text, bool bSuccess)
	{
		FNotificationInfo Info(Text);
		Info.ExpireDuration = 3.0f;
		Info.bFireAndForget = true;
		if (TSharedPtr<SNotificationItem> Item = FSlateNotificationManager::Get().AddNotification(Info))
		{
			Item->SetCompletionState(bSuccess ? SNotificationItem::CS_Success : SNotificationItem::CS_Fail);
		}
		UE_LOG(LogTemp, Log, TEXT("CCGP Screenshot: %s"), *Text.ToString());
	}

	/** Captures on the next tick (after the menu or key press is handled) */
	void Capture(bool bAllWindows)
	{
		FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([bAllWindows](float)
		{
			if (!FSlateApplication::IsInitialized())
			{
				return false;
			}
			TArray<FString> Files;
			if (bAllWindows)
			{
				TArray<TSharedRef<SWindow>> Windows;
				FSlateApplication::Get().GetAllVisibleWindowsOrdered(Windows);
				int32 Index = 0;
				for (const TSharedRef<SWindow>& Window : Windows)
				{
					// Not tooltips, menus or notifications
					if (Window->IsRegularWindow())
					{
						const FString File = SaveWindow(Window, FString::Printf(TEXT("_%d"), Index++));
						if (!File.IsEmpty())
						{
							Files.Add(File);
						}
					}
				}
			}
			else
			{
				TSharedPtr<SWindow> Window = FSlateApplication::Get().GetActiveTopLevelRegularWindow();
				if (!Window.IsValid())
				{
					TArray<TSharedRef<SWindow>> Windows = FSlateApplication::Get().GetInteractiveTopLevelWindows();
					if (Windows.Num())
					{
						Window = Windows[0];
					}
				}
				if (Window.IsValid())
				{
					const FString File = SaveWindow(Window.ToSharedRef(), FString());
					if (!File.IsEmpty())
					{
						Files.Add(File);
					}
				}
			}
			if (Files.Num())
			{
				Notify(FText::Format(LOCTEXT("Saved", "Screenshot saved: {0}"), FText::FromString(FString::Join(Files, TEXT(", ")))), true);
			}
			else
			{
				Notify(LOCTEXT("Failed", "Screenshot failed"), false);
			}
			return false;
		}));
	}

	/** Ctrl+Shift+F12 anywhere in the editor */
	class FHotkey : public IInputProcessor
	{
	public:
		virtual void Tick(const float DeltaTime, FSlateApplication& SlateApp, TSharedRef<ICursor> Cursor) override {}

		virtual bool HandleKeyDownEvent(FSlateApplication& SlateApp, const FKeyEvent& InKeyEvent) override
		{
			if (InKeyEvent.GetKey() == EKeys::F12 && InKeyEvent.IsControlDown() && InKeyEvent.IsShiftDown() && !InKeyEvent.IsAltDown()
				&& !InKeyEvent.IsRepeat())
			{
				Capture(false);
				return true;
			}
			return false;
		}

		virtual const TCHAR* GetDebugName() const override { return TEXT("CCGPScreenshot"); }
	};

	TSharedPtr<FHotkey> Hotkey;
	IConsoleObject* Command = nullptr;
	FDelegateHandle MenuHandle;

	void Register()
	{
		if (FSlateApplication::IsInitialized() && !Hotkey.IsValid())
		{
			Hotkey = MakeShared<FHotkey>();
			FSlateApplication::Get().RegisterInputPreProcessor(Hotkey);
		}
		if (!Command)
		{
			Command = IConsoleManager::Get().RegisterConsoleCommand(TEXT("CCGP.Screenshot"),
				TEXT("Saves the active editor window as a PNG in <project>/Saved/CCGPScreenshots (CCGP.Screenshot all: every editor window)"),
				FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args)
				{
					Capture(Args.Num() > 0 && Args[0].Equals(TEXT("all"), ESearchCase::IgnoreCase));
				}));
		}
		MenuHandle = UToolMenus::RegisterStartupCallback(FSimpleMulticastDelegate::FDelegate::CreateLambda([]
		{
			// The Tools menu of the level editor and the asset editors
			UToolMenu* Menu = UToolMenus::Get()->ExtendMenu("MainFrame.MainMenu.Tools");
			FToolMenuSection& Section = Menu->FindOrAddSection("CCGP", LOCTEXT("Section", "CCGP"));
			Section.AddMenuEntry("CCGPScreenshot",
				LOCTEXT("MenuLabel", "CCGP Screenshot (Ctrl+Shift+F12)"),
				LOCTEXT("MenuTooltip", "Saves this editor window as a PNG in <project>/Saved/CCGPScreenshots"),
				FSlateIcon(FAppStyle::GetAppStyleSetName(), "LevelEditor.Tabs.Viewports"),
				FUIAction(FExecuteAction::CreateLambda([] { Capture(false); })));
		}));
	}

	void Unregister()
	{
		if (Hotkey.IsValid() && FSlateApplication::IsInitialized())
		{
			FSlateApplication::Get().UnregisterInputPreProcessor(Hotkey);
		}
		Hotkey.Reset();
		if (Command)
		{
			IConsoleManager::Get().UnregisterConsoleObject(Command);
			Command = nullptr;
		}
		UToolMenus::UnRegisterStartupCallback(MenuHandle);
		if (UToolMenus* Menus = UToolMenus::TryGet())
		{
			Menus->RemoveEntry("MainFrame.MainMenu.Tools", "CCGP", "CCGPScreenshot");
		}
	}
}

#undef LOCTEXT_NAMESPACE
