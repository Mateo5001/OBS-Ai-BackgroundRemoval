// AI background removal filter: segments the person with an ONNX model and
// uses the resulting mask as alpha. No chroma key needed.
//
// Render thread: render source -> downscale on GPU to model size -> read back
//                (tiny) -> hand to worker; upload latest mask; draw with mask.
// Worker thread: run model, add objects that differ from a captured empty
//                background (e.g. the chair), temporal smoothing, publish mask
//                together with the frame it belongs to.
// Shader:        the mask is always slightly older than the frame on screen, so
//                areas that moved since are corrected with the captured background.
//                Edges are then refined at full resolution.

#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>
#include <util/platform.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mask-ops.hpp"
#include "segmenter.hpp"

#define S_MODEL "model"
#define S_DEVICE "device"
#define S_THRESHOLD "threshold"
#define S_FEATHER "feather"
#define S_SMOOTHING "smoothing"
#define S_CAPTURE_DELAY "capture_delay"
#define S_OBJECT_SENS "object_sensitivity"
#define S_INSTANT "instant_correction"
#define S_REFINE "refine_edges"

enum { DEVICE_CPU = 0, DEVICE_GPU = 1 };
enum { MODEL_FAST = 0, MODEL_QUALITY = 1 };

static const char *model_file(int model)
{
	return model == MODEL_QUALITY ? "models/rvm_mobilenetv3_fp32.onnx" : "models/selfie_segmentation.onnx";
}

// Image handed from the worker to the render thread. w == 0 means "none".
struct image_update {
	std::vector<uint8_t> bgra;
	uint32_t w = 0, h = 0;
	bool dirty = false;
};

struct bgr_filter {
	obs_source_t *source = nullptr;

	// Graphics (render thread only)
	gs_effect_t *effect = nullptr;
	gs_eparam_t *p_image = nullptr, *p_mask = nullptr, *p_background = nullptr, *p_texel = nullptr;
	gs_eparam_t *p_threshold = nullptr, *p_feather = nullptr, *p_object_sens = nullptr;
	gs_eparam_t *p_has_background = nullptr, *p_refine = nullptr;
	gs_texrender_t *full = nullptr, *small = nullptr, *combined = nullptr;
	gs_stagesurf_t *stage = nullptr;
	gs_texture_t *mask_tex = nullptr, *background_tex = nullptr;
	uint64_t last_render = 0;
	bool frame_ready = false;           // the source was already processed this frame
	gs_texture_t *frame_mask = nullptr; // mask for this frame, null = pass the image through

	// Settings read by the render thread
	std::atomic<float> threshold{0.5f}, feather{0.1f};
	std::atomic<bool> instant{true}, refine{true};

	// Shared with worker
	std::string ref_path; // saved empty-background capture
	std::atomic<float> smoothing{0.5f};
	std::atomic<float> object_sens{0.12f};
	std::atomic<int> want_config{-1}; // model * 2 + device
	std::atomic<int> in_w{0}, in_h{0};
	std::atomic<uint64_t> capture_start{0}; // countdown start (os_gettime_ns), 0 = none
	std::atomic<int> capture_delay{5};

	std::mutex mtx; // protects everything below
	std::condition_variable cv;
	bool stop = false;
	bool has_frame = false;
	bool capture_next = false;
	bool clear_ref = false;
	int failed_config = -1;     // the want_config whose model could not be loaded
	std::vector<uint8_t> frame; // tightly packed BGRA
	uint32_t frame_w = 0, frame_h = 0;
	uint64_t frame_ts = 0;
	image_update mask;       // rgb: source frame, a: mask
	image_update background; // empty when there's no usable capture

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

// Empty-background capture at model input size, tightly packed BGRA.
struct reference {
	std::vector<uint8_t> bgra;
	std::vector<float> gain; // dark_gain() of each pixel
	uint32_t w = 0, h = 0;

	void update_gain()
	{
		gain.resize((size_t)w * h);
		for (size_t i = 0; i < gain.size(); i++)
			gain[i] = dark_gain(&bgra[i * 4]);
	}
};

// File format: width, height (uint32), then packed RGB.
static void save_reference(const std::string &path, const reference &r)
{
	FILE *fp = os_fopen(path.c_str(), "wb");
	if (!fp) {
		blog(LOG_WARNING, "[ai-bgremoval] could not save background to '%s'", path.c_str());
		return;
	}
	const size_t n = (size_t)r.w * r.h;
	std::vector<uint8_t> rgb(n * 3);
	for (size_t i = 0; i < n; i++)
		for (size_t c = 0; c < 3; c++)
			rgb[i * 3 + c] = r.bgra[i * 4 + 2 - c];
	fwrite(&r.w, sizeof(r.w), 1, fp);
	fwrite(&r.h, sizeof(r.h), 1, fp);
	fwrite(rgb.data(), 1, rgb.size(), fp);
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
		const size_t n = (size_t)w * h;
		std::vector<uint8_t> rgb(n * 3);
		if (fread(rgb.data(), 1, rgb.size(), fp) == rgb.size()) {
			r.w = w;
			r.h = h;
			r.bgra.assign(n * 4, 255);
			for (size_t i = 0; i < n; i++)
				for (size_t c = 0; c < 3; c++)
					r.bgra[i * 4 + 2 - c] = rgb[i * 3 + c];
			r.update_gain();
		}
	}
	fclose(fp);
}

// Logs the average cost once per model load, so slow setups can be diagnosed.
struct timing {
	static constexpr int SAMPLES = 300;
	int count = 0;
	uint64_t inference = 0, total = 0;

	void add(uint64_t inference_ns, uint64_t total_ns)
	{
		if (count >= SAMPLES)
			return;
		inference += inference_ns;
		total += total_ns;
		if (++count == SAMPLES)
			blog(LOG_INFO, "[ai-bgremoval] average over %d frames: model %.1f ms, mask ready after %.1f ms",
			     SAMPLES, (double)inference / SAMPLES / 1e6, (double)total / SAMPLES / 1e6);
	}
};

// Failed inferences in a row before giving up on the GPU.
constexpr int MAX_GPU_FAILURES = 10;

static void worker_loop(bgr_filter *f)
{
	std::unique_ptr<Segmenter> seg;
	int loaded_for = -1;
	std::vector<uint8_t> frame, prev;
	std::vector<float> prob, smooth, diff, tmp;
	std::vector<float> ref_diff;
	std::vector<float> person;
	mask_cleaner cleaner;
	bool publish_ref = true;
	int failures = 0;    // inferences failed in a row
	bool warned = false; // failure already logged for this model
	timing stats;
	reference ref;
	load_reference(f->ref_path, ref);
	if (ref.w)
		blog(LOG_INFO, "[ai-bgremoval] using saved background %ux%u", ref.w, ref.h);

	const auto use_model = [&](int config, bool gpu) {
		seg = load_segmenter(config / 2, gpu);
		loaded_for = config;
		smooth.clear();
		publish_ref = true;
		failures = 0;
		warned = false;
		stats = timing();
		f->in_w = seg ? seg->inputWidth() : 0;
		f->in_h = seg ? seg->inputHeight() : 0;

		std::lock_guard<std::mutex> lk(f->mtx);
		f->failed_config = seg ? -1 : config;
		if (!seg) {
			f->capture_next = false; // don't let it fire when another model is chosen
			f->mask = image_update();
			f->mask.dirty = true;
		}
	};

	for (;;) {
		std::unique_lock<std::mutex> lk(f->mtx);
		f->cv.wait(lk, [&] {
			return f->stop || f->clear_ref || f->has_frame || f->want_config.load() != loaded_for;
		});

		// Before anything else, even stopping: the saved file must go away
		// also when the filter is hidden and no frames arrive.
		if (f->clear_ref) {
			f->clear_ref = false;
			lk.unlock();
			ref = reference();
			publish_ref = true;
			os_unlink(f->ref_path.c_str());
			blog(LOG_INFO, "[ai-bgremoval] background capture cleared");
			continue;
		}
		if (f->stop)
			return;

		const int want = f->want_config.load();
		if (want != loaded_for) {
			lk.unlock();
			use_model(want, want % 2 == DEVICE_GPU);
			continue;
		}

		frame.swap(f->frame);
		const uint32_t fw = f->frame_w, fh = f->frame_h;
		const uint64_t ts = f->frame_ts;
		f->has_frame = false;
		// Right after a model change the frame can still have the old size. Skip
		// it, but keep a pending capture for the next one.
		if (!seg || (int)fw != seg->inputWidth() || (int)fh != seg->inputHeight())
			continue;
		const bool capture = f->capture_next;
		f->capture_next = false;
		lk.unlock();

		if (capture) {
			ref.bgra = frame;
			ref.w = fw;
			ref.h = fh;
			ref.update_gain();
			publish_ref = true;
			save_reference(f->ref_path, ref);
			blog(LOG_INFO, "[ai-bgremoval] background captured (%ux%u)", fw, fh);
		}

		const size_t n = (size_t)fw * fh;
		const uint64_t start = os_gettime_ns();
		try {
			seg->run(frame.data(), fw * 4, prob);
			if (prob.size() != n)
				throw std::runtime_error("mask size differs from input size");
		} catch (const std::exception &e) {
			if (!warned)
				blog(LOG_WARNING, "[ai-bgremoval] inference failed: %s", e.what());
			warned = true;
			if (++failures >= MAX_GPU_FAILURES && seg->usesGpu()) {
				blog(LOG_WARNING, "[ai-bgremoval] the GPU keeps failing, switching to CPU");
				use_model(loaded_for, false);
			}
			continue;
		}
		failures = 0;
		const uint64_t inferred = os_gettime_ns();

		const bool use_ref = ref.w == fw && ref.h == fh;
		if (use_ref) {
			// Pixels that differ from the empty background are foreground:
			// this keeps the chair (or anything else that wasn't there).
			const float sens = f->object_sens.load();
			color_difference(frame.data(), ref.bgra.data(), (int)fw, (int)fh, ref_diff, tmp);
			person = prob;
			for (size_t i = 0; i < n; i++) {
				ref_diff[i] *= ref.gain[i];
				prob[i] = std::max(prob[i], smoothstepf(sens, sens * 1.5f + 0.02f, ref_diff[i]));
			}
			cleaner.run(prob, person, ref_diff, sens, (int)fw, (int)fh);
		}

		if (smooth.size() != n) {
			smooth = prob;
		} else {
			color_difference(frame.data(), prev.data(), (int)fw, (int)fh, diff, tmp);
			smooth_mask(smooth, prob, diff, f->smoothing.load());
		}
		prev = frame;

		for (size_t i = 0; i < n; i++)
			frame[i * 4 + 3] = (uint8_t)std::lround(std::clamp(smooth[i], 0.0f, 1.0f) * 255.0f);

		lk.lock();
		f->mask.bgra.swap(frame);
		f->mask.w = fw;
		f->mask.h = fh;
		f->mask.dirty = true;
		if (publish_ref) {
			f->background.bgra = use_ref ? ref.bgra : std::vector<uint8_t>();
			f->background.w = use_ref ? fw : 0;
			f->background.h = use_ref ? fh : 0;
			f->background.dirty = true;
			publish_ref = false;
		}
		lk.unlock();
		stats.add(inferred - start, os_gettime_ns() - ts);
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
	f->instant = obs_data_get_bool(settings, S_INSTANT);
	f->refine = obs_data_get_bool(settings, S_REFINE);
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
		f->p_background = gs_effect_get_param_by_name(f->effect, "background");
		f->p_texel = gs_effect_get_param_by_name(f->effect, "texel");
		f->p_object_sens = gs_effect_get_param_by_name(f->effect, "object_sens");
		f->p_has_background = gs_effect_get_param_by_name(f->effect, "has_background");
		f->p_refine = gs_effect_get_param_by_name(f->effect, "refine");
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
	gs_texrender_destroy(f->combined);
	gs_stagesurface_destroy(f->stage);
	gs_texture_destroy(f->mask_tex);
	gs_texture_destroy(f->background_tex);
	obs_leave_graphics();
	delete f;
}

// Returns true while the countdown runs. It only advances while the filter is
// being drawn: if it was disabled or hidden, the countdown starts over, so the
// capture never happens by surprise the moment it's shown again.
static bool capture_countdown(bgr_filter *f)
{
	const uint64_t now = os_gettime_ns();
	const bool was_hidden = now - f->last_render > 1000000000ULL;
	f->last_render = now;

	uint64_t start = f->capture_start.load();
	if (!start)
		return false;
	if (was_hidden) {
		f->capture_start.compare_exchange_strong(start, now);
		return true;
	}
	if (now < start + (uint64_t)f->capture_delay.load() * 1000000000ULL)
		return true;
	std::lock_guard<std::mutex> lk(f->mtx);
	if (f->capture_start.compare_exchange_strong(start, 0)) { // not cancelled meanwhile
		if (f->failed_config == f->want_config.load())
			blog(LOG_WARNING, "[ai-bgremoval] background not captured: there is no model loaded");
		else
			f->capture_next = true;
	}
	return true;
}

static bool on_capture(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<bgr_filter *>(data);
	f->capture_start = os_gettime_ns();
	blog(LOG_INFO, "[ai-bgremoval] capturing background in %d s", f->capture_delay.load());
	return false;
}

static bool on_clear(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<bgr_filter *>(data);
	{
		std::lock_guard<std::mutex> lk(f->mtx);
		f->capture_start = 0;
		f->capture_next = false;
		f->clear_ref = true;
	}
	f->cv.notify_one();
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
	obs_data_set_default_bool(settings, S_INSTANT, true);
	obs_data_set_default_bool(settings, S_REFINE, true);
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
	obs_properties_add_bool(p, S_REFINE, obs_module_text("Refine"));

	obs_properties_t *bg = obs_properties_create();
	obs_properties_add_text(bg, "capture_help", obs_module_text("Capture.Help"), OBS_TEXT_INFO);
	obs_properties_add_int(bg, S_CAPTURE_DELAY, obs_module_text("Capture.Delay"), 0, 30, 1);
	obs_properties_add_button2(bg, "capture", obs_module_text("Capture.Button"), on_capture, data);
	obs_properties_add_button2(bg, "clear", obs_module_text("Capture.Clear"), on_clear, data);
	obs_properties_add_float_slider(bg, S_OBJECT_SENS, obs_module_text("Capture.Sensitivity"), 0.02, 0.5, 0.01);
	obs_properties_add_bool(bg, S_INSTANT, obs_module_text("Capture.Instant"));
	obs_properties_add_group(p, "objects", obs_module_text("Capture.Group"), OBS_GROUP_NORMAL, bg);
	return p;
}

static void draw_texture(gs_effect_t *effect, gs_texture_t *tex, uint32_t w, uint32_t h, const char *technique = "Draw")
{
	while (gs_effect_loop(effect, technique))
		gs_draw_sprite(tex, 0, w, h);
}

// Downscale the frame to model input size on the GPU and hand it to the worker.
// A frame still waiting is replaced, so the model always gets the newest one.
static void send_frame(bgr_filter *f, gs_texture_t *tex, uint32_t w, uint32_t h)
{
	const uint64_t ts = os_gettime_ns();
	const int iw = f->in_w, ih = f->in_h;
	if (iw <= 0 || ih <= 0)
		return;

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
		const size_t row = (size_t)iw * 4;
		f->frame.resize(row * (size_t)ih);
		for (size_t y = 0; y < (size_t)ih; y++)
			memcpy(&f->frame[y * row], ptr + y * linesize, row);
		f->frame_w = (uint32_t)iw;
		f->frame_h = (uint32_t)ih;
		f->frame_ts = ts;
		f->has_frame = true;
	}
	gs_stagesurface_unmap(f->stage);
	f->cv.notify_one();
}

static void upload(gs_texture_t *&tex, image_update &img)
{
	if (!img.dirty)
		return;
	img.dirty = false;

	if (tex && (gs_texture_get_width(tex) != img.w || gs_texture_get_height(tex) != img.h)) {
		gs_texture_destroy(tex);
		tex = nullptr;
	}
	if (!img.w || !img.h)
		return;
	if (!tex) {
		const uint8_t *p = img.bgra.data();
		tex = gs_texture_create(img.w, img.h, GS_BGRA, 1, &p, GS_DYNAMIC);
	} else {
		gs_texture_set_image(tex, img.bgra.data(), img.w * 4, false);
	}
}

// libobs forgets every parameter when a technique ends: call before each one.
static void set_params(bgr_filter *f, gs_texture_t *image, gs_texture_t *mask)
{
	gs_effect_set_texture(f->p_image, image);
	gs_effect_set_texture(f->p_mask, mask);
	struct vec2 texel;
	vec2_set(&texel, 1.0f / (float)gs_texture_get_width(f->mask_tex),
		 1.0f / (float)gs_texture_get_height(f->mask_tex));
	gs_effect_set_vec2(f->p_texel, &texel);
	gs_effect_set_texture(f->p_background, f->background_tex ? f->background_tex : f->mask_tex);
	gs_effect_set_float(f->p_has_background, f->background_tex ? 1.0f : 0.0f);
	gs_effect_set_float(f->p_object_sens, f->object_sens.load());
	gs_effect_set_float(f->p_threshold, f->threshold);
	gs_effect_set_float(f->p_feather, f->feather);
	gs_effect_set_float(f->p_refine, f->refine ? 1.0f : 0.0f);
}

// Corrects the mask where the image moved since it was computed. Returns the
// original mask when there is no captured background to compare with.
static gs_texture_t *combine_mask(bgr_filter *f)
{
	gs_texture_t *current = f->small ? gs_texrender_get_texture(f->small) : nullptr;
	if (!f->instant || !current || !f->background_tex)
		return f->mask_tex;

	const uint32_t w = gs_texture_get_width(f->mask_tex), h = gs_texture_get_height(f->mask_tex);
	if (!f->combined)
		f->combined = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	gs_texrender_reset(f->combined);
	if (!gs_texrender_begin(f->combined, w, h))
		return f->mask_tex;
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	set_params(f, current, f->mask_tex);
	draw_texture(f->effect, current, w, h, "Combine");
	gs_blend_state_pop();
	gs_texrender_end(f->combined);
	return gs_texrender_get_texture(f->combined);
}

// Renders the source, hands it to the worker and gets the newest mask ready.
static bool process_frame(bgr_filter *f, obs_source_t *target, uint32_t w, uint32_t h)
{
	const bool counting_down = capture_countdown(f);

	if (!f->full)
		f->full = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	gs_texrender_reset(f->full);

	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (!gs_texrender_begin(f->full, w, h)) {
		gs_blend_state_pop();
		return false;
	}
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	obs_source_video_render(target);
	gs_texrender_end(f->full);

	send_frame(f, gs_texrender_get_texture(f->full), w, h);
	gs_blend_state_pop();

	{
		std::lock_guard<std::mutex> lk(f->mtx);
		upload(f->mask_tex, f->mask);
		upload(f->background_tex, f->background);
	}

	// No mask yet (model loading or failed), or counting down to a capture (so
	// the user can check the frame is empty): pass the image through.
	f->frame_mask = f->mask_tex && !counting_down ? combine_mask(f) : nullptr;
	return true;
}

static void bgr_tick(void *data, float)
{
	static_cast<bgr_filter *>(data)->frame_ready = false;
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

	// OBS draws the filter once per view the source is in (preview, program,
	// projectors...): process each frame only the first time.
	gs_texture_t *tex = f->frame_ready ? gs_texrender_get_texture(f->full) : nullptr;
	if (!tex || gs_texture_get_width(tex) != w || gs_texture_get_height(tex) != h) {
		f->frame_ready = process_frame(f, target, w, h);
		if (!f->frame_ready) {
			obs_source_skip_video_filter(f->source);
			return;
		}
		tex = gs_texrender_get_texture(f->full);
	}

	if (f->frame_mask) {
		set_params(f, tex, f->frame_mask);
		draw_texture(f->effect, tex, w, h);
	} else {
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
	info.video_tick = bgr_tick;
	info.video_render = bgr_render;
	obs_register_source(&info);
}
