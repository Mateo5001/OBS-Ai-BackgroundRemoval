#include <obs-module.h>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-ai-bgremoval", "en-US")

void bgr_register_filter(void);

MODULE_EXPORT const char *obs_module_description(void)
{
	return "AI background removal using person segmentation (no chroma key)";
}

bool obs_module_load(void)
{
	bgr_register_filter();
	blog(LOG_INFO, "[ai-bgremoval] plugin loaded");
	return true;
}
