#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

// Wraps an ONNX person-segmentation model. Two kinds are supported, detected
// from the model's inputs:
//  - single-image models (e.g. MediaPipe Selfie Segmentation), NHWC or NCHW
//  - Robust Video Matting (RVM): recurrent, keeps state between frames, which
//    gives stable edges and fine detail (hands, hair).
class Segmenter {
public:
	// Throws std::exception (Ort::Exception) if the model can't be loaded.
	Segmenter(const std::string &modelPathUtf8, bool useGpu);

	int inputWidth() const { return inW_; }
	int inputHeight() const { return inH_; }
	int maskWidth() const { return outW_; }
	int maskHeight() const { return outH_; }
	bool isRvm() const { return rvm_; }

	// bgra: inputWidth x inputHeight pixels, BGRA8.
	// mask receives maskWidth*maskHeight person probabilities (~0..1).
	void run(const uint8_t *bgra, uint32_t linesize, std::vector<float> &mask);

private:
	void readMask(const Ort::Value &out, std::vector<float> &mask);
	void resetState();

	Ort::Session session_{nullptr};
	std::vector<std::string> inNames_, outNames_;
	std::vector<int64_t> inShape_;
	std::vector<float> input_;
	float gamma_ = 1.0f; // brightens dark frames for the model
	int inW_ = 0, inH_ = 0, outW_ = 0, outH_ = 0;
	bool inNchw_ = false;

	// RVM only
	bool rvm_ = false;
	std::vector<Ort::Value> rec_; // recurrent state r1..r4, fed back each frame
	float zero_ = 0.0f;
	float downsample_ = 0.5f;
};
