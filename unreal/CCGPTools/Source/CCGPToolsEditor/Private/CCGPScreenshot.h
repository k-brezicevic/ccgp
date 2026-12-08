#pragma once

/**
 * CCGP Screenshot: saves the active editor window (with its viewports, menus closed) as a PNG in
 * <project>/Saved/CCGPScreenshots/CCGP_<date>_<time>.png. Ctrl+Shift+F12 in any editor window, Tools > CCGP Screenshot,
 * or the console command CCGP.Screenshot [all] (all: every visible editor window, one PNG each).
 */
namespace CCGPScreenshot
{
	void Register();
	void Unregister();
}
