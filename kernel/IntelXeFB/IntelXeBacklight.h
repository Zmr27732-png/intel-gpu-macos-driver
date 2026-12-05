// SPDX-License-Identifier: MIT
// Pure-C++ eDP AUX backlight protocol planning & conversion for IntelXeFB (Lunar Lake Display 20.00 / Xe2_LPD).
// Header-only and IOKit-free so every protocol detection, IEEE-754 binary16 DisplayID luminance parse, and
// perceptual/linear brightness conversion is unit-tested on the host (tests/backlight_test.cpp).
//
// Supports two AUX protocols (matching Linux drivers/gpu/drm/i915/display/intel_dp_aux_backlight.c):
//   1. Intel eDP HDR TCON AUX Nits (DPCD 0x340..0x344, 0x354..0x355) — used by Lunar Lake OLED panels
//      (e.g. EDO EE00QBA62.A: cap1=0x57 bit4=NITS_CAP, ctrl=0x10 AUX_ENABLE, 0x354/0x355 = 507 nits).
//   2. Standard VESA eDP 1.2–1.4b AUX Backlight (DPCD 0x701..0x702, 0x720..0x724) — fallback for non-HDR eDP panels.
//
// Zero floating-point / SSE instructions (100% kernel-safe integer arithmetic).
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace xebl {

// DPCD addresses
constexpr uint32_t kDpcdIntelHdrCap0      = 0x340;
constexpr uint32_t kDpcdIntelHdrCap1      = 0x341;
constexpr uint32_t kDpcdIntelHdrCap2      = 0x342;
constexpr uint32_t kDpcdIntelHdrCtrl      = 0x344;
constexpr uint32_t kDpcdIntelNitsLsb      = 0x354;   // 2-byte little-endian nits (0x354 LSB, 0x355 MSB)

constexpr uint8_t  kIntelCap1Nits         = 1u << 4; // INTEL_EDP_HDR_TCON_BRIGHTNESS_NITS_CAP
constexpr uint8_t  kIntelCtrlAuxEnable    = 1u << 4; // INTEL_EDP_HDR_TCON_BRIGHTNESS_AUX_ENABLE

constexpr uint32_t kDpcdEdpCap1           = 0x701;
constexpr uint32_t kDpcdEdpBlCap          = 0x702;
constexpr uint32_t kDpcdEdpDispCtrl       = 0x720;
constexpr uint32_t kDpcdEdpBlModeSet      = 0x721;
constexpr uint32_t kDpcdEdpBlMsb          = 0x722;
constexpr uint32_t kDpcdEdpBlLsb          = 0x723;
constexpr uint32_t kDpcdEdpPwmBitCount    = 0x724;

constexpr uint8_t  kEdpCap1TconBl         = 1u << 0; // DP_EDP_TCON_BACKLIGHT_ADJUSTMENT_CAP
constexpr uint8_t  kEdpBlCapAuxSet        = 1u << 1; // DP_EDP_BACKLIGHT_BRIGHTNESS_AUX_SET_CAP
constexpr uint8_t  kEdpBlCap16Bit         = 1u << 2; // DP_EDP_BACKLIGHT_BRIGHTNESS_BYTE_COUNT (1 = 16-bit)
constexpr uint8_t  kEdpDispCtrlBlEnable   = 1u << 0; // DP_EDP_BACKLIGHT_ENABLE
constexpr uint8_t  kEdpBlModeMask         = 0x03u;
constexpr uint8_t  kEdpBlModeDpcd         = 0x02u;   // DP_EDP_BACKLIGHT_CONTROL_MODE_DPCD

constexpr uint32_t kUiMax                 = 1024u;   // macOS IODisplayParameters "brightness" range [0, 1024]
constexpr uint32_t kLinMax                = 65536u;  // macOS IODisplayParameters "linear-brightness" 16.16 range [0, 65536]

enum Mode : uint8_t {
	kModeNone         = 0,
	kModeIntelHdrNits = 1,
	kModeVesaAux      = 2,
};

struct ProbeInput {
	bool isLnl;
	bool hasAux;
	uint8_t intelCap0;
	uint8_t intelCap1;
	uint8_t intelCap2;
	uint8_t intelCtrl;
	uint16_t intelBootNits;
	uint8_t edpCap1;
	uint8_t edpBlCap;
	uint8_t edpPwmBits;
	uint16_t vesaBootRaw;
	uint16_t edidMinNits;   // 0 if unknown
	uint16_t edidMaxNits;   // 0 if unknown
};

struct Plan {
	Mode mode;
	uint16_t hwMin;         // minimum non-zero hardware level (e.g. 10 nits, or 1 for VESA)
	uint16_t hwMax;         // maximum hardware level (e.g. 507 nits, or 0xFFFF / 0xFF for VESA)
	uint16_t hwCur;         // initial hardware level (0..hwMax)
	uint8_t vesaBytes;      // 1 or 2 (VESA mode only)
	uint8_t vesaShift;      // left shift if pwmBits < 8*vesaBytes (VESA mode only)
};

// Pure-integer IEEE-754 binary16 (half-precision float) -> rounded uint16_t (clamped to [0, 65535]).
// Used to decode DisplayID 2.0 Display Parameters Data Block (tag 0x21) luminance values without FPU/SSE.
static inline uint16_t f16ToU16(uint16_t h)
{
	if (h & 0x8000u) return 0;   // negative -> 0
	const uint32_t exp = (h >> 10) & 0x1Fu;
	const uint32_t mant = h & 0x03FFu;
	if (exp == 0 || exp == 31u) return 0;   // zero / subnormal (< 6e-5) / inf / NaN
	const int32_t shift = (int32_t)exp - 25;   // value = (1024 + mant) * 2^(exp - 15 - 10)
	const uint32_t sig = 1024u + mant;
	if (shift >= 0) {
		if (shift >= 16) return 65535u;
		const uint32_t v = sig << shift;
		return v > 65535u ? 65535u : (uint16_t)v;
	}
	const uint32_t rshift = (uint32_t)(-shift);
	if (rshift >= 31u) return 0;
	return (uint16_t)(sig >> rshift);   // floor: 507.5 nits -> 507 (matches GOP 0x01fb, never exceeds rated max)
}

// Parse DisplayID 2.0 Display Parameters Data Block (tag 0x21, len >= 27) from EDID extension blocks.
// Extracts max luminance (full-frame, bytes 21..22) and min luminance (bytes 25..26).
static inline bool parseDisplayIdLuminance(const uint8_t *edid, uint32_t edidLen, uint16_t *minNits, uint16_t *maxNits)
{
	if (!edid || edidLen < 256u || !minNits || !maxNits) return false;
	*minNits = 0;
	*maxNits = 0;
	for (uint32_t blk = 1; (blk + 1u) * 128u <= edidLen; blk++) {
		const uint8_t *ext = edid + blk * 128u;
		if (ext[0] != 0x70u) continue;   // DisplayID extension tag
		const uint8_t ver = ext[1];
		if ((ver & 0xF0u) != 0x20u) continue;   // DisplayID 2.x
		uint32_t sectionLen = ext[2];
		if (sectionLen > 121u) sectionLen = 121u;
		uint32_t pos = 5u;
		const uint32_t end = 5u + sectionLen;
		while (pos + 3u <= end) {
			const uint8_t tag = ext[pos];
			const uint8_t dlen = ext[pos + 2u];
			if (pos + 3u + dlen > end) break;
			if (tag == 0x21u && dlen >= 27u) {
				const uint8_t *d = ext + pos + 3u;
				const uint16_t rawMax = (uint16_t)((uint32_t)d[21] | ((uint32_t)d[22] << 8));
				const uint16_t rawMin = (uint16_t)((uint32_t)d[25] | ((uint32_t)d[26] << 8));
				const uint16_t mx = f16ToU16(rawMax);
				const uint16_t mn = f16ToU16(rawMin);
				if (mx >= 50u && mx <= 10000u) {
					*maxNits = mx;
					*minNits = (mn > 0 && mn < mx) ? mn : 10u;
					return true;
				}
			}
			pos += 3u + dlen;
		}
	}
	return false;
}

static inline Plan computePlan(const ProbeInput &in)
{
	Plan p = {};
	if (!in.isLnl || !in.hasAux) return p;

	// Priority 1: Intel eDP HDR TCON AUX Nits protocol (0x340..0x355).
	if ((in.intelCap1 & kIntelCap1Nits) && ((in.intelCtrl & kIntelCtrlAuxEnable) || (in.intelCap2 & 0x01u))) {
		p.mode = kModeIntelHdrNits;
		uint16_t mx = in.edidMaxNits;
		if (mx < 50u || mx > 4000u) mx = (in.intelBootNits >= 50u && in.intelBootNits <= 4000u) ? in.intelBootNits : 400u;
		if (in.intelBootNits > mx && in.intelBootNits <= 4000u) mx = in.intelBootNits;
		uint16_t mn = (in.edidMinNits >= 1u && in.edidMinNits < mx / 2u) ? in.edidMinNits : 10u;
		if (mn >= mx) mn = 1u;
		p.hwMin = mn;
		p.hwMax = mx;
		p.hwCur = (in.intelBootNits > 0 && in.intelBootNits <= mx) ? in.intelBootNits : mx;
		return p;
	}

	// Priority 2: Standard VESA eDP AUX backlight (0x720..0x724).
	if ((in.edpCap1 & kEdpCap1TconBl) && (in.edpBlCap & kEdpBlCapAuxSet)) {
		p.mode = kModeVesaAux;
		const bool is16 = (in.edpBlCap & kEdpBlCap16Bit) != 0;
		p.vesaBytes = is16 ? 2u : 1u;
		uint8_t bits = in.edpPwmBits;
		const uint8_t maxBits = is16 ? 16u : 8u;
		if (bits == 0 || bits > maxBits) bits = maxBits;
		p.vesaShift = (uint8_t)(maxBits - bits);
		p.hwMax = (uint16_t)((1u << bits) - 1u);
		p.hwMin = (p.hwMax >= 100u) ? (uint16_t)(p.hwMax / 100u) : 1u;
		uint16_t cur = (uint16_t)(in.vesaBootRaw >> p.vesaShift);
		if (cur > p.hwMax) cur = p.hwMax;
		p.hwCur = cur ? cur : p.hwMax;
		return p;
	}

	return p;
}

// Perceptual macOS slider [0..kUiMax] -> hardware level [0, hwMin..hwMax].
// Quadratic gamma (y = x^2) gives smooth, natural OLED dimming steps across the entire F1/F2 range.
static inline uint16_t uiToHw(const Plan &p, uint32_t ui)
{
	if (p.mode == kModeNone || p.hwMax == 0) return 0;
	if (ui == 0) return 0;
	if (ui >= kUiMax) return p.hwMax;
	const uint64_t span = (uint64_t)(p.hwMax - p.hwMin);
	const uint64_t num = span * (uint64_t)ui * (uint64_t)ui + ((uint64_t)kUiMax * kUiMax) / 2u;
	const uint64_t hw = (uint64_t)p.hwMin + num / ((uint64_t)kUiMax * kUiMax);
	return hw > p.hwMax ? p.hwMax : (uint16_t)hw;
}

// Linear macOS slider [0..kLinMax] -> hardware level [0, hwMin..hwMax].
static inline uint16_t linearToHw(const Plan &p, uint32_t lin)
{
	if (p.mode == kModeNone || p.hwMax == 0) return 0;
	if (lin == 0) return 0;
	if (lin >= kLinMax) return p.hwMax;
	const uint64_t span = (uint64_t)(p.hwMax - p.hwMin);
	const uint64_t hw = (uint64_t)p.hwMin + (span * lin + kLinMax / 2u) / kLinMax;
	return hw > p.hwMax ? p.hwMax : (uint16_t)hw;
}

// Integer square root (floor) for 64-bit unsigned, zero FPU/SSE.
static inline uint32_t isqrt64(uint64_t x)
{
	uint64_t lo = 0, hi = (x < (1ull << 32)) ? x : (1ull << 32);
	while (lo < hi) {
		const uint64_t mid = lo + (hi - lo + 1u) / 2u;
		if (mid <= x / mid) lo = mid;
		else hi = mid - 1u;
	}
	return (uint32_t)lo;
}

static inline uint32_t hwToUi(const Plan &p, uint16_t hw)
{
	if (p.mode == kModeNone || p.hwMax == 0 || hw == 0) return 0;
	if (hw >= p.hwMax) return kUiMax;
	if (hw <= p.hwMin) return 1u;
	const uint64_t span = (uint64_t)(p.hwMax - p.hwMin);
	const uint64_t frac2 = ((uint64_t)(hw - p.hwMin) * (uint64_t)kUiMax * kUiMax + span / 2u) / span;
	uint32_t ui = isqrt64(frac2);
	if (ui == 0) ui = 1u;
	if (ui > kUiMax) ui = kUiMax;
	return ui;
}

static inline uint32_t hwToLinear(const Plan &p, uint16_t hw)
{
	if (p.mode == kModeNone || p.hwMax == 0 || hw == 0) return 0;
	if (hw >= p.hwMax) return kLinMax;
	if (hw <= p.hwMin) return 1u;
	const uint64_t span = (uint64_t)(p.hwMax - p.hwMin);
	uint32_t lin = (uint32_t)(((uint64_t)(hw - p.hwMin) * kLinMax + span / 2u) / span);
	if (lin == 0) lin = 1u;
	if (lin > kLinMax) lin = kLinMax;
	return lin;
}

// Encode hardware level into the 2-byte DPCD payload (little-endian for Intel HDR nits, big-endian for VESA AUX).
static inline uint32_t encodePayload(const Plan &p, uint16_t hw, uint8_t out[2])
{
	if (p.mode == kModeIntelHdrNits) {
		out[0] = (uint8_t)(hw & 0xFFu);
		out[1] = (uint8_t)((hw >> 8) & 0xFFu);
		return 2u;
	}
	if (p.mode == kModeVesaAux) {
		const uint16_t raw = (uint16_t)(hw << p.vesaShift);
		if (p.vesaBytes == 2u) {
			out[0] = (uint8_t)((raw >> 8) & 0xFFu);
			out[1] = (uint8_t)(raw & 0xFFu);
			return 2u;
		}
		out[0] = (uint8_t)(raw & 0xFFu);
		out[1] = 0;
		return 1u;
	}
	out[0] = out[1] = 0;
	return 0;
}

static inline const char *modeName(Mode m)
{
	switch (m) {
	case kModeIntelHdrNits: return "intel-hdr-nits";
	case kModeVesaAux:      return "vesa-aux";
	default:                return "none";
	}
}

}   // namespace xebl
