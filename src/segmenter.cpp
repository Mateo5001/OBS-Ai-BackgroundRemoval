#include "segmenter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#include <dml_provider_factory.h>
#endif

static Ort::Env &ortEnv()
{
	// One Env per process, as ONNX Runtime recommends.
	static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "obs-ai-bgremoval");
	return env;
}

#ifdef _WIN32
static std::wstring widen(const std::string &s)
{
	int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
	if (n <= 1)
		return {};
	std::wstring w((size_t)n - 1, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
	return w;
}

// ONNX Runtime loads DirectML.dll by name, which picks the outdated copy in
// System32 (Windows 10 ships 1.0). Load the one next to this plugin first so
// the name resolves to it.
static bool loadBundledDirectML()
{
	static const bool ok = [] {
		HMODULE self = nullptr;
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
						GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
					reinterpret_cast<LPCWSTR>(&loadBundledDirectML), &self))
			return false;
		wchar_t buf[MAX_PATH];
		DWORD n = GetModuleFileNameW(self, buf, MAX_PATH);
		if (n == 0 || n == MAX_PATH)
			return false;
		std::wstring path(buf, n);
		path = path.substr(0, path.find_last_of(L"\\/") + 1) + L"DirectML.dll";
		return LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) != nullptr;
	}();
	return ok;
}
#endif

// Dynamic dimensions come back as -1; use a sane default.
static int dimOr(int64_t d, int fallback)
{
	return d > 0 ? (int)d : fallback;
}

Segmenter::Segmenter(const std::string &path, bool useGpu) : gpu_(useGpu)
{
	Ort::SessionOptions opts;
	opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
	opts.SetIntraOpNumThreads(2);

	if (useGpu) {
#ifdef _WIN32
		// DirectML works on any DX12 GPU (AMD, NVIDIA, Intel).
		if (!loadBundledDirectML())
			throw std::runtime_error("could not load the plugin's bundled DirectML.dll");
		opts.DisableMemPattern();
		opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
		Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, 0));
#else
		throw std::runtime_error("GPU inference is only implemented for Windows (DirectML)");
#endif
	}

#ifdef _WIN32
	session_ = Ort::Session(ortEnv(), widen(path).c_str(), opts);
#else
	session_ = Ort::Session(ortEnv(), path.c_str(), opts);
#endif

	Ort::AllocatorWithDefaultOptions alloc;
	for (size_t i = 0; i < session_.GetInputCount(); i++) {
		inNames_.push_back(session_.GetInputNameAllocated(i, alloc).get());
		if (inNames_.back() == "downsample_ratio")
			rvm_ = true;
	}

	auto in = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
	if (in.size() != 4)
		throw std::runtime_error("model input must be 4D (NHWC or NCHW)");

	if (rvm_) {
		// RVM takes any size; 640x360 with internal downsampling 0.5 keeps
		// hands sharp while staying light on mid-range GPUs.
		inNchw_ = true;
		inW_ = 640;
		inH_ = 360;
		outNames_ = {"pha", "r1o", "r2o", "r3o", "r4o"};
		resetState();
	} else {
		inNchw_ = in[1] == 3;
		inH_ = dimOr(inNchw_ ? in[2] : in[1], 256);
		inW_ = dimOr(inNchw_ ? in[3] : in[2], 256);
		outNames_ = {session_.GetOutputNameAllocated(0, alloc).get()};
	}
	inShape_ = inNchw_ ? std::vector<int64_t>{1, 3, inH_, inW_} : std::vector<int64_t>{1, inH_, inW_, 3};
	input_.resize((size_t)inW_ * inH_ * 3);
}

void Segmenter::resetState()
{
	// RVM's documented initial state: four [1,1,1,1] zero tensors.
	static const int64_t shape[] = {1, 1, 1, 1};
	auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	rec_.clear();
	for (int i = 0; i < 4; i++)
		rec_.push_back(Ort::Value::CreateTensor<float>(mem, &zero_, 1, shape, 4));
}

void Segmenter::run(const uint8_t *bgra, uint32_t linesize, std::vector<float> &mask)
{
	const size_t plane = (size_t)inW_ * inH_;

	// The models were trained on well-lit images: show them dark rooms
	// brightened. Changes slowly so the result doesn't flicker.
	uint64_t sum = 0;
	size_t count = 0;
	for (int y = 0; y < inH_; y += 4)
		for (int x = 0; x < inW_; x += 4, count++)
			sum += bgra[(size_t)y * linesize + (size_t)x * 4 + 1];
	const float mean = std::clamp((float)sum / (float)count / 255.0f, 0.01f, 0.99f);
	gamma_ += 0.1f * (std::clamp(std::log(0.5f) / std::log(mean), 0.5f, 1.0f) - gamma_);
	float lut[256];
	for (int i = 0; i < 256; i++)
		lut[i] = std::pow((float)i / 255.0f, gamma_);

	for (int y = 0; y < inH_; y++) {
		const uint8_t *row = bgra + (size_t)y * linesize;
		for (int x = 0; x < inW_; x++) {
			const uint8_t *p = row + (size_t)x * 4;
			const float r = lut[p[2]], g = lut[p[1]], b = lut[p[0]];
			const size_t i = (size_t)y * inW_ + x;
			if (inNchw_) {
				input_[i] = r;
				input_[plane + i] = g;
				input_[2 * plane + i] = b;
			} else {
				input_[i * 3] = r;
				input_[i * 3 + 1] = g;
				input_[i * 3 + 2] = b;
			}
		}
	}

	auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	std::vector<Ort::Value> ins;
	std::vector<const char *> inNames, outNames;
	static const int64_t scalarShape[] = {1};
	for (const auto &name : inNames_) {
		inNames.push_back(name.c_str());
		if (name == "downsample_ratio")
			ins.push_back(Ort::Value::CreateTensor<float>(mem, &downsample_, 1, scalarShape, 1));
		else if (name.size() == 3 && name[0] == 'r' && name[2] == 'i') // r1i..r4i
			ins.push_back(std::move(rec_[(size_t)(name[1] - '1')]));
		else
			ins.push_back(Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(),
								      inShape_.data(), inShape_.size()));
	}
	for (const auto &name : outNames_)
		outNames.push_back(name.c_str());

	std::vector<Ort::Value> outs;
	try {
		outs = session_.Run(Ort::RunOptions{nullptr}, inNames.data(), ins.data(), ins.size(), outNames.data(),
				    outNames.size());
	} catch (...) {
		if (rvm_)
			resetState(); // state was moved into the failed call
		throw;
	}

	readMask(outs[0], mask);
	if (rvm_)
		for (size_t i = 0; i < 4; i++)
			rec_[i] = std::move(outs[i + 1]);
}

void Segmenter::readMask(const Ort::Value &out, std::vector<float> &mask)
{
	// Accept [1,H,W,C], [1,C,H,W] or [1,H,W]; person = last channel.
	auto shape = out.GetTensorTypeAndShapeInfo().GetShape();
	int c = 1, outW = 0, outH = 0;
	bool nchw = false;
	if (shape.size() == 4 && shape[3] <= 2) {
		outH = (int)shape[1];
		outW = (int)shape[2];
		c = (int)shape[3];
	} else if (shape.size() == 4) {
		nchw = true;
		c = (int)shape[1];
		outH = (int)shape[2];
		outW = (int)shape[3];
	} else if (shape.size() == 3) {
		outH = (int)shape[1];
		outW = (int)shape[2];
	} else {
		throw std::runtime_error("unexpected model output shape");
	}

	const float *o = out.GetTensorData<float>();
	const size_t n = (size_t)outW * outH;
	const size_t ch = (size_t)c - 1;
	mask.resize(n);
	for (size_t i = 0; i < n; i++)
		mask[i] = nchw ? o[ch * n + i] : o[i * c + ch];
}