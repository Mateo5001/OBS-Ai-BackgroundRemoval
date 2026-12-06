// AI background removal filter: segments the person with an ONNX model and
// uses the resulting mask as alpha. No chroma key needed.
//
// Render thread: render source -> downscale on GPU to model size -> read back
//                (tiny) -> hand to worker; upload latest mask; draw with mask.
// Worker thread: run model, add objects that differ from a captured empty
//                background (e.g. the chair), temporal smoothing, publish mask.

#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/platform.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "segmenter.hpp"

#define S_MODEL "model"
#define S_DEVICE "device"
#define S_THRESHOLD "threshold"
#define S_FEATHER "feather"
#define S_SMOOTHING "smoothing"
#define S_CAPTURE_DELAY "capture_delay"
#define S_OBJECT_SENS "object_sensitivity"

enum { DEVICE_CPU = 0, DEVICE_GPU = 1 };
enum { MODEL_FAST = 0, MODEL_QUALITY = 1 };

static const char *model_file(int model)
{
	return model == MODEL_QUALITY ? "models/rvm_mobilenetv3_fp32.onnx" : "models/selfie_segmentation.onnx";
}

struct bgr_filter {
	obs_source_t *source = nullptr;

	// Graphics (render thread only)
	gs_effect_t *effect = nullptr;
	gs_eparam_t *p_image = nullptr, *p_mask = nullptr, *p_threshold = nullptr, *p_feather = nullptr;
	gs_texrender_t *full = nullptr, *small = nullptr;
	gs_stagesurf_t *stage = nullptr;
	gs_texture_t *mask_tex = nullptr;
	uint32_t mask_tex_w = 0, mask_tex_h = 0;
	float threshold = 0.5f, feather = 0.1f;

	// Shared with worker
	std::string ref_path; // saved empty-background capture
	std::atomic<float> smoothing{0.5f};
	std::atomic<float> object_sens{0.12f};
	std::atomic<int> want_config{-1}; // model * 2 + device
	std::atomic<int> in_w{0}, in_h{0};
	std::atomic<uint64_t> capture_deadline{0}; // os_gettime_ns, 0 = none
	int capture_delay = 5;
	bool capture_next = false;
	bool clear_ref = false;

	std::mutex mtx;
	std::condition_variable cv;
	bool stop = false;
	bool has_frame = false;
	std::vector<uint8_t> frame;
	uint32_t frame_w = 0, frame_h = 0, frame_linesize = 0;
	bool mask_dirty = false;
	std::vector<uint8_t> mask;
	uint32_t mask_w = 0, mask_h = 0;

	std::thread worker;
};

static std::unique_ptr<Segmenter> load_segmenter(int model, bool gpu)
{
	char *p = obs_module_file(model_file(model));
	if (!p) {
		blog(LOG_ERROR, "[ai-bgremoval] model file data/%s not found", model_file(model));
		return nullptr;
	}
	const std::string path = p;
	bfree(p);

	if (gpu) {
		try {
			auto s = std::make_unique<Segmenter>(path, true);
			blog(LOG_INFO, "[ai-bgremoval] %s loaded on GPU (DirectML)", model_file(model));
			return s;
		} catch (const std::exception &e) {
			blog(LOG_WARNING, "[ai-bgremoval] GPU init failed, falling back to CPU: %s", e.what());
		}
	}
	try {
		auto s = std::make_unique<Segmenter>(path, false);
		blog(LOG_INFO, "[ai-bgremoval] %s loaded on CPU", model_file(model));
		return s;
	} catch (const std::exception &e) {
		blog(LOG_ERROR, "[ai-bgremoval] could not load model '%s': %s", path.c_str(), e.what());
		return nullptr;
	}
}

// Empty-background capture, packed RGB at model input size.
struct reference {
	std::vector<uint8_t> rgb;
	uint32_t w = 0, h = 0;
};

static void save_reference(const std::string &path, const reference &r)
{
	FILE *fp = os_fopen(path.c_str(), "wb");
	if (!fp) {
		blog(LOG_WARNING, "[ai-bgremoval] could not save background to '%s'", path.c_str());
		return;
	}
	fwrite(&r.w, sizeof(r.w), 1, fp);
	fwrite(&r.h, sizeof(r.h), 1, fp);
	fwrite(r.rgb.data(), 1, r.rgb.size(), fp);
	fclose(fp);
}

static void load_reference(const std::string &path, reference &r)
{
	FILE *fp = os_fopen(path.c_str(), "rb");
	if (!fp)
		return;
	uint32_t w = 0, h = 0;
	if (fread(&w, sizeof(w), 1, fp) == 1 && fread(&h, sizeof(h), 1, fp) == 1 && w > 0 && h > 0 && w <= 4096 &&
	    h <= 4096) {
		r.rgb.resize((size_t)w * h * 3);
		if (fread(r.rgb.data(), 1, r.rgb.size(), fp) == r.rgb.size()) {
			r.w = w;
			r.h = h;
		} else {
			r.rgb.clear();
		}
	}
	fclose(fp);
}

static void capture_reference(const uint8_t *bgra, uint32_t ls, uint32_t w, uint32_t h, reference &r)
{
	r.w = w;
	r.h = h;
	r.rgb.resize((size_t)w * h * 3);
	for (uint32_t y = 0; y < h; y++) {
		for (uint32_t x = 0; x < w; x++) {
			const uint8_t *p = bgra + (size_t)y * ls + (size_t)x * 4;
			uint8_t *q = &r.rgb[((size_t)y * w + x) * 3];
			q[0] = p[2];
			q[1] = p[1];
			q[2] = p[0];
		}
	}
}

static float smoothstepf(float e0, float e1, float x)
{
	const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

// Pixels that differ from the empty background are foreground: this is what
// keeps the chair (or anything else that wasn't there) visible.
static void object_mask(const uint8_t *bgra, uint32_t ls, const reference &r, float sens, std::vector<float> &diff,
			std::vector<float> &tmp)
{
	const int w = (int)r.w, h = (int)r.h;
	const size_t n = (size_t)w * h;
	diff.resize(n);
	tmp.resize(n);
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			const size_t i = (size_t)y * w + x;
			const uint8_t *p = bgra + (size_t)y * ls + (size_t)x * 4;
			const uint8_t *q = &r.rgb[i * 3];
			diff[i] = (float)(std::abs(p[2] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[0] - q[2])) /
				  (3.0f * 255.0f);
		}
	}

	// 5x5 box blur (separable) to suppress camera noise.
	const int R = 2;
	const float norm = 1.0f / (2 * R + 1);
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) {
			float s = 0.0f;
			for (int k = -R; k <= R; k++)
				s += diff[(size_t)y * w + std::clamp(x + k, 0, w - 1)];
			tmp[(size_t)y * w + x] = s * norm;
		}
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) {
			float s = 0.0f;
			for (int k = -R; k <= R; k++)
				s += tmp[(size_t)std::clamp(y + k, 0, h - 1) * w + x];
			diff[(size_t)y * w + x] = smoothstepf(sens, sens * 1.5f + 0.02f, s * norm);
		}
}

static void worker_loop(bgr_filter *f)
{
	std::unique_ptr<Segmenter> seg;
	int loaded_for = -1;
	std::vector<uint8_t> frame;
	std::vector<float> prob, smooth, diff, tmp;
	reference ref;
	load_reference(f->ref_path, ref);
	if (ref.w)
		blog(LOG_INFO, "[ai-bgremoval] using saved background %ux%u", ref.w, ref.h);

	for (;;) {
		std::unique_lock<std::mutex> lk(f->mtx);
		f->cv.wait(lk, [&] { return f->stop || f->has_frame || f->want_config.load() != loaded_for; });
		if (f->stop)
			return;

		const int want = f->want_config.load();
		if (want != loaded_for) {
			lk.unlock();
			seg = load_segmenter(want / 2, want % 2 == DEVICE_GPU);
			loaded_for = want;
			smooth.clear();
			f->in_w = seg ? seg->inputWidth() : 0;
			f->in_h = seg ? seg->inputHeight() : 0;
			if (!seg) {
				lk.lock();
				f->mask.clear();
				f->mask_w = f->mask_h = 0;
				f->mask_dirty = true;
			}
			continue;
		}

		frame.swap(f->frame);
		const uint32_t fw = f->frame_w, fh = f->frame_h, ls = f->frame_linesize;
		f->has_frame = false;
		const bool capture = f->capture_next;
		const bool clear = f->clear_ref;
		f->capture_next = f->clear_ref = false;
		lk.unlock();

		if (clear) {
			ref = reference();
			os_unlink(f->ref_path.c_str());
			blog(LOG_INFO, "[ai-bgremoval] background capture cleared");
		}
		if (!seg || (int)fw != seg->inputWidth() || (int)fh != seg->inputHeight())
			continue;
		if (capture) {
			capture_reference(frame.data(), ls, fw, fh, ref);
			save_reference(f->ref_path, ref);
			blog(LOG_INFO, "[ai-bgremoval] background captured (%ux%u)", fw, fh);
		}

		try {
			seg->run(frame.data(), ls, prob);
		} catch (const std::exception &e) {
			blog(LOG_WARNING, "[ai-bgremoval] inference failed: %s", e.what());
			continue;
		}

		if (ref.w == fw && ref.h == fh && prob.size() == (size_t)fw * fh) {
			object_mask(frame.data(), ls, ref, f->object_sens.load(), diff, tmp);
			for (size_t i = 0; i < prob.size(); i++)
				prob[i] = std::max(prob[i], diff[i]);
		}

		// Exponential moving average reduces edge flicker between frames.
		const float a = f->smoothing.load();
		if (smooth.size() != prob.size()) {
			smooth = prob;
		} else {
			for (size_t i = 0; i < prob.size(); i++)
				smooth[i] = a * smooth[i] + (1.0f - a) * prob[i];
		}

		std::vector<uint8_t> out(smooth.size());
		for (size_t i = 0; i < smooth.size(); i++)
			out[i] = (uint8_t)std::lround(std::clamp(smooth[i], 0.0f, 1.0f) * 255.0f);

		lk.lock();
		f->mask.swap(out);
		f->mask_w = (uint32_t)seg->maskWidth();
		f->mask_h = (uint32_t)seg->maskHeight();
		f->mask_dirty = true;
	}
}

static const char *bgr_get_name(void *)
{
	return obs_module_text("FilterName");
}

static void bgr_update(void *data, obs_data_t *settings)
{
	auto *f = static_cast<bgr_filter *>(data);
	f->threshold = (float)obs_data_get_double(settings, S_THRESHOLD);
	f->feather = std::max((float)obs_data_get_double(settings, S_FEATHER), 0.001f);
	f->smoothing = (float)obs_data_get_double(settings, S_SMOOTHING);
	f->object_sens = (float)obs_data_get_double(settings, S_OBJECT_SENS);
	f->capture_delay = (int)obs_data_get_int(settings, S_CAPTURE_DELAY);
	{
		std::lock_guard<std::mutex> lk(f->mtx);
		f->want_config =
			(int)obs_data_get_int(settings, S_MODEL) * 2 + (int)obs_data_get_int(settings, S_DEVICE);
	}
	f->cv.notify_one();
}

static void *bgr_create(obs_data_t *settings, obs_source_t *source)
{
	auto *f = new bgr_filter();
	f->source = source;

	// One saved background per filter instance.
	if (char *dir = obs_module_config_path("")) {
		os_mkdirs(dir);
		bfree(dir);
	}
	const std::string name = std::string("background_") + obs_source_get_uuid(source) + ".bin";
	if (char *ref = obs_module_config_path(name.c_str())) {
		f->ref_path = ref;
		bfree(ref);
	}

	char *effect_path = obs_module_file("effects/mask_alpha.effect");
	obs_enter_graphics();
	f->effect = gs_effect_create_from_file(effect_path, nullptr);
	if (f->effect) {
		f->p_image = gs_effect_get_param_by_name(f->effect, "image");
		f->p_mask = gs_effect_get_param_by_name(f->effect, "mask");
		f->p_threshold = gs_effect_get_param_by_name(f->effect, "threshold");
		f->p_feather = gs_effect_get_param_by_name(f->effect, "feather");
	}
	obs_leave_graphics();
	bfree(effect_path);
	if (!f->effect)
		blog(LOG_ERROR, "[ai-bgremoval] could not load effects/mask_alpha.effect");

	bgr_update(f, settings);
	f->worker = std::thread(worker_loop, f);
	return f;
}

static void bgr_destroy(void *data)
{
	auto *f = static_cast<bgr_filter *>(data);
	{
		std::lock_guard<std::mutex> lk(f->mtx);
		f->stop = true;
	}
	f->cv.notify_one();
	if (f->worker.joinable())
		f->worker.join();

	obs_enter_graphics();
	gs_effect_destroy(f->effect);
	gs_texrender_destroy(f->full);
	gs_texrender_destroy(f->small);
	gs_stagesurface_destroy(f->stage);
	gs_texture_destroy(f->mask_tex);
	obs_leave_graphics();
	delete f;
}

static void bgr_tick(void *data, float)
{
	auto *f = static_cast<bgr_filter *>(data);
	const uint64_t deadline = f->capture_deadline.load();
	if (deadline && os_gettime_ns() >= deadline) {
		f->capture_deadline = 0;
		std::lock_guard<std::mutex> lk(f->mtx);
		f->capture_next = true;
	}
}

static bool on_capture(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<bgr_filter *>(data);
	f->capture_deadline = os_gettime_ns() + (uint64_t)f->capture_delay * 1000000000ULL;
	blog(LOG_INFO, "[ai-bgremoval] capturing background in %d s", f->capture_delay);
	return false;
}

static bool on_clear(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<bgr_filter *>(data);
	f->capture_deadline = 0;
	std::lock_guard<std::mutex> lk(f->mtx);
	f->clear_ref = true;
	return false;
}

static void bgr_defaults(obs_data_t *settings)
{
	obs_data_set_default_int(settings, S_MODEL, MODEL_QUALITY);
#ifdef _WIN32
	obs_data_set_default_int(settings, S_DEVICE, DEVICE_GPU);
#else
	obs_data_set_default_int(settings, S_DEVICE, DEVICE_CPU);
#endif
	obs_data_set_default_double(settings, S_THRESHOLD, 0.5);
	obs_data_set_default_double(settings, S_FEATHER, 0.1);
	obs_data_set_default_double(settings, S_SMOOTHING, 0.3);
	obs_data_set_default_int(settings, S_CAPTURE_DELAY, 5);
	obs_data_set_default_double(settings, S_OBJECT_SENS, 0.12);
}

static obs_properties_t *bgr_properties(void *data)
{
	obs_properties_t *p = obs_properties_create();
	obs_property_t *model = obs_properties_add_list(p, S_MODEL, obs_module_text("Model"), OBS_COMBO_TYPE_LIST,
							OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(model, obs_module_text("Model.Quality"), MODEL_QUALITY);
	obs_property_list_add_int(model, obs_module_text("Model.Fast"), MODEL_FAST);

	obs_property_t *dev = obs_properties_add_list(p, S_DEVICE, obs_module_text("Device"), OBS_COMBO_TYPE_LIST,
						      OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(dev, obs_module_text("Device.CPU"), DEVICE_CPU);
#ifdef _WIN32
	obs_property_list_add_int(dev, obs_module_text("Device.GPU"), DEVICE_GPU);
#endif
	obs_properties_add_float_slider(p, S_THRESHOLD, obs_module_text("Threshold"), 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(p, S_FEATHER, obs_module_text("Feather"), 0.0, 0.5, 0.01);
	obs_properties_add_float_slider(p, S_SMOOTHING, obs_module_text("Smoothing"), 0.0, 0.95, 0.01);

	obs_properties_t *bg = obs_properties_create();
	obs_properties_add_text(bg, "capture_help", obs_module_text("Capture.Help"), OBS_TEXT_INFO);
	obs_properties_add_int(bg, S_CAPTURE_DELAY, obs_module_text("Capture.Delay"), 0, 30, 1);
	obs_properties_add_button2(bg, "capture", obs_module_text("Capture.Button"), on_capture, data);
	obs_properties_add_button2(bg, "clear", obs_module_text("Capture.Clear"), on_clear, data);
	obs_properties_add_float_slider(bg, S_OBJECT_SENS, obs_module_text("Capture.Sensitivity"), 0.02, 0.5, 0.01);
	obs_properties_add_group(p, "objects", obs_module_text("Capture.Group"), OBS_GROUP_NORMAL, bg);
	return p;
}

static void draw_texture(gs_effect_t *effect, gs_texture_t *tex, uint32_t w, uint32_t h)
{
	while (gs_effect_loop(effect, "Draw"))
		gs_draw_sprite(tex, 0, w, h);
}

// Downscale the frame to model input size on the GPU and queue it for the worker.
static void send_frame(bgr_filter *f, gs_texture_t *tex, uint32_t w, uint32_t h)
{
	const int iw = f->in_w, ih = f->in_h;
	if (iw <= 0 || ih <= 0)
		return;
	{
		std::lock_guard<std::mutex> lk(f->mtx);
		if (f->has_frame) // worker still busy: skip this frame
			return;
	}

	if (!f->small)
		f->small = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	gs_texrender_reset(f->small);
	if (!gs_texrender_begin(f->small, (uint32_t)iw, (uint32_t)ih))
		return;
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), tex);
	draw_texture(def, tex, w, h);
	gs_texrender_end(f->small);

	if (f->stage && (gs_stagesurface_get_width(f->stage) != (uint32_t)iw ||
			 gs_stagesurface_get_height(f->stage) != (uint32_t)ih)) {
		gs_stagesurface_destroy(f->stage);
		f->stage = nullptr;
	}
	if (!f->stage)
		f->stage = gs_stagesurface_create((uint32_t)iw, (uint32_t)ih, GS_BGRA);
	gs_stage_texture(f->stage, gs_texrender_get_texture(f->small));

	uint8_t *ptr = nullptr;
	uint32_t linesize = 0;
	if (!gs_stagesurface_map(f->stage, &ptr, &linesize))
		return;
	{
		std::lock_guard<std::mutex> lk(f->mtx);
		f->frame.assign(ptr, ptr + (size_t)linesize * (size_t)ih);
		f->frame_w = (uint32_t)iw;
		f->frame_h = (uint32_t)ih;
		f->frame_linesize = linesize;
		f->has_frame = true;
	}
	gs_stagesurface_unmap(f->stage);
	f->cv.notify_one();
}

static void upload_mask(bgr_filter *f)
{
	std::lock_guard<std::mutex> lk(f->mtx);
	if (!f->mask_dirty)
		return;
	f->mask_dirty = false;

	if (f->mask_tex && (f->mask_tex_w != f->mask_w || f->mask_tex_h != f->mask_h)) {
		gs_texture_destroy(f->mask_tex);
		f->mask_tex = nullptr;
	}
	if (f->mask_w == 0 || f->mask_h == 0)
		return;
	if (!f->mask_tex) {
		const uint8_t *p = f->mask.data();
		f->mask_tex = gs_texture_create(f->mask_w, f->mask_h, GS_R8, 1, &p, GS_DYNAMIC);
		f->mask_tex_w = f->mask_w;
		f->mask_tex_h = f->mask_h;
	} else {
		gs_texture_set_image(f->mask_tex, f->mask.data(), f->mask_w, false);
	}
}

static void bgr_render(void *data, gs_effect_t *)
{
	auto *f = static_cast<bgr_filter *>(data);
	obs_source_t *target = obs_filter_get_target(f->source);
	const uint32_t w = target ? obs_source_get_base_width(target) : 0;
	const uint32_t h = target ? obs_source_get_base_height(target) : 0;
	if (!target || !w || !h || !f->effect) {
		obs_source_skip_video_filter(f->source);
		return;
	}

	if (!f->full)
		f->full = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	gs_texrender_reset(f->full);

	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (!gs_texrender_begin(f->full, w, h)) {
		gs_blend_state_pop();
		obs_source_skip_video_filter(f->source);
		return;
	}
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	obs_source_video_render(target);
	gs_texrender_end(f->full);

	gs_texture_t *tex = gs_texrender_get_texture(f->full);
	send_frame(f, tex, w, h);
	gs_blend_state_pop();

	upload_mask(f);

	if (f->mask_tex) {
		gs_effect_set_texture(f->p_image, tex);
		gs_effect_set_texture(f->p_mask, f->mask_tex);
		gs_effect_set_float(f->p_threshold, f->threshold);
		gs_effect_set_float(f->p_feather, f->feather);
		draw_texture(f->effect, tex, w, h);
	} else {
		// No mask yet (model loading or failed): pass the image through.
		gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
		gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), tex);
		draw_texture(def, tex, w, h);
	}
}

extern "C" void bgr_register_filter(void)
{
	obs_source_info info = {};
	info.id = "ai_background_removal_filter";
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_VIDEO;
	info.get_name = bgr_get_name;
	info.create = bgr_create;
	info.destroy = bgr_destroy;
	info.update = bgr_update;
	info.get_defaults = bgr_defaults;
	info.get_properties = bgr_properties;
	info.video_render = bgr_render;
	info.video_tick = bgr_tick;
	obs_register_source(&info);
}
