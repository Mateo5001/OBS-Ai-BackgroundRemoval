#pragma once

// Per-pixel mask maths used by the worker thread. No OBS dependencies.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Colour change (0..1) between two frames that counts as movement. Below LO is
// camera noise. Keep in sync with data/effects/mask_alpha.effect.
constexpr float MOTION_LO = 0.04f;
constexpr float MOTION_HI = 0.10f;

inline float smoothstepf(float e0, float e1, float x)
{
	const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

// Mean colour difference (0..1) of two tightly packed BGRA images, smoothed
// with a 5x5 box to suppress camera noise.
inline void color_difference(const uint8_t *a, const uint8_t *b, int w, int h, std::vector<float> &out,
			     std::vector<float> &tmp)
{
	constexpr int R = 2;
	const float norm = 1.0f / (3.0f * 255.0f * (2 * R + 1) * (2 * R + 1));
	const size_t n = (size_t)w * h;
	out.resize(n);
	tmp.resize(n);
	for (size_t i = 0; i < n; i++) {
		const uint8_t *p = a + i * 4, *q = b + i * 4;
		out[i] = (float)(std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2]));
	}

	// Running sums: cost doesn't depend on the radius. Values are integers
	// small enough to be exact in float, so the sums don't drift.
	for (int y = 0; y < h; y++) {
		const float *src = &out[(size_t)y * w];
		float *dst = &tmp[(size_t)y * w];
		float s = 0.0f;
		for (int k = -R; k <= R; k++)
			s += src[std::clamp(k, 0, w - 1)];
		for (int x = 0; x < w; x++) {
			dst[x] = s;
			s += src[std::min(x + R + 1, w - 1)] - src[std::max(x - R, 0)];
		}
	}
	std::vector<float> sum((size_t)w, 0.0f);
	for (int k = -R; k <= R; k++)
		for (int x = 0; x < w; x++)
			sum[x] += tmp[(size_t)std::clamp(k, 0, h - 1) * w + x];
	for (int y = 0; y < h; y++) {
		const float *add = &tmp[(size_t)std::min(y + R + 1, h - 1) * w];
		const float *sub = &tmp[(size_t)std::max(y - R, 0) * w];
		float *dst = &out[(size_t)y * w];
		for (int x = 0; x < w; x++) {
			dst[x] = sum[x] * norm;
			sum[x] += add[x] - sub[x];
		}
	}
}

// Exponential moving average that switches off where the image moved: still
// areas stay flicker-free, moving ones leave no trail.
inline void smooth_mask(std::vector<float> &smooth, const std::vector<float> &mask, const std::vector<float> &motion,
			float amount)
{
	for (size_t i = 0; i < mask.size(); i++) {
		const float a = amount * (1.0f - smoothstepf(MOTION_LO, MOTION_HI, motion[i]));
		smooth[i] = a * smooth[i] + (1.0f - a) * mask[i];
	}
}

// Dark things on a dark background differ little in absolute terms, so there
// the difference counts more. Same as bg_diff() in mask_alpha.effect.
inline float dark_gain(const uint8_t *bgra)
{
	const float lum = (float)(bgra[0] + bgra[1] + bgra[2]) / (3.0f * 255.0f);
	return std::clamp(0.35f / (lum + 0.03f), 1.0f, 3.5f);
}

// Finds connected regions and calls fn(cells, touches_border) for each one.
template<typename In, typename Fn>
inline void for_each_region(int w, int h, std::vector<uint8_t> &seen, std::vector<int> &cells, In in, Fn fn)
{
	seen.assign((size_t)w * h, 0);
	for (int start = 0; start < w * h; start++) {
		if (seen[start] || !in(start))
			continue;
		cells.assign(1, start);
		seen[start] = 1;
		bool border = false;
		for (size_t k = 0; k < cells.size(); k++) {
			const int c = cells[k], x = c % w, y = c / w;
			border = border || x == 0 || y == 0 || x == w - 1 || y == h - 1;
			const int next[4] = {x > 0 ? c - 1 : -1, x < w - 1 ? c + 1 : -1, y > 0 ? c - w : -1,
					     y < h - 1 ? c + w : -1};
			for (const int n : next) {
				if (n >= 0 && !seen[n] && in(n)) {
					seen[n] = 1;
					cells.push_back(n);
				}
			}
		}
		fn(cells, border);
	}
}

struct mask_cleaner {
	std::vector<float> grid, person_grid, diff_grid;
	std::vector<uint8_t> seen;
	std::vector<int> cells;

	// Drops small loose specks (background things that were nudged) and fills
	// small holes, larger ones only if they don't really show the background.
	// person: what the model found; mask: person plus objects; diff: difference
	// from the background.
	void run(std::vector<float> &mask, const std::vector<float> &person, const std::vector<float> &diff, float sens,
		 int w, int h)
	{
		constexpr int S = 2; // works on a half-size grid
		const int gw = w / S, gh = h / S;
		const size_t max_speck = (size_t)(gw * gh) / 40, max_hole = (size_t)(gw * gh) / 150;
		grid.resize((size_t)gw * gh);
		person_grid.resize(grid.size());
		diff_grid.resize(grid.size());
		for (int y = 0; y < gh; y++) {
			for (int x = 0; x < gw; x++) {
				const size_t g = (size_t)y * gw + x, i = (size_t)(y * S) * w + x * S;
				grid[g] = std::max(std::max(mask[i], mask[i + 1]),
						   std::max(mask[i + w], mask[i + w + 1]));
				person_grid[g] = person[i];
				diff_grid[g] = diff[i];
			}
		}
		const auto set = [&](float v) {
			for (const int c : cells) {
				const size_t i = (size_t)(c / gw * S) * w + c % gw * S;
				mask[i] = mask[i + 1] = mask[i + w] = mask[i + w + 1] = v;
				grid[c] = v;
			}
		};
		for_each_region(
			gw, gh, seen, cells, [&](int c) { return grid[c] > 0.1f; },
			[&](const std::vector<int> &r, bool) {
				if (r.size() > max_speck)
					return;
				for (const int c : r)
					if (person_grid[c] > 0.5f)
						return;
				set(0.0f);
			});
		for_each_region(
			gw, gh, seen, cells, [&](int c) { return grid[c] < 0.9f; },
			[&](const std::vector<int> &r, bool border) {
				if (border || r.size() > max_hole)
					return;
				float sum = 0.0f;
				for (const int c : r)
					sum += diff_grid[c];
				if (r.size() < max_hole / 3 || sum > sens * 0.25f * (float)r.size())
					set(1.0f);
			});
	}
};
