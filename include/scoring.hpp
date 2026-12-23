#ifndef SCORING_H_
#define SCORING_H_

#include <stdint.h>

void scoreFun(

		const uint16_t * __restrict sum_000_controls, const uint16_t * __restrict sum_001_controls,
		const uint16_t * __restrict sum_010_controls, const uint16_t * __restrict sum_011_controls,
		const uint16_t * __restrict sum_100_controls, const uint16_t * __restrict sum_101_controls,
		const uint16_t * __restrict sum_110_controls, const uint16_t * __restrict sum_111_controls,

		const uint16_t * __restrict sum_002_controls, const uint16_t * __restrict sum_012_controls,
		const uint16_t * __restrict sum_020_controls, const uint16_t * __restrict sum_021_controls, const uint16_t * __restrict sum_022_controls,
		const uint16_t * __restrict sum_102_controls, const uint16_t * __restrict sum_112_controls,
		const uint16_t * __restrict sum_120_controls, const uint16_t * __restrict sum_121_controls, const uint16_t * __restrict sum_122_controls,
		const uint16_t * __restrict sum_200_controls, const uint16_t * __restrict sum_201_controls, const uint16_t * __restrict sum_202_controls,
		const uint16_t * __restrict sum_210_controls, const uint16_t * __restrict sum_211_controls, const uint16_t * __restrict sum_212_controls,
		const uint16_t * __restrict sum_220_controls, const uint16_t * __restrict sum_221_controls, const uint16_t * __restrict sum_222_controls,

		const uint16_t * __restrict sum_000_cases, const uint16_t * __restrict sum_001_cases,
		const uint16_t * __restrict sum_010_cases, const uint16_t * __restrict sum_011_cases,
		const uint16_t * __restrict sum_100_cases, const uint16_t * __restrict sum_101_cases,
		const uint16_t * __restrict sum_110_cases, const uint16_t * __restrict sum_111_cases,

		const uint16_t * __restrict sum_002_cases, const uint16_t * __restrict sum_012_cases,
		const uint16_t * __restrict sum_020_cases, const uint16_t * __restrict sum_021_cases, const uint16_t * __restrict sum_022_cases,
		const uint16_t * __restrict sum_102_cases, const uint16_t * __restrict sum_112_cases,
		const uint16_t * __restrict sum_120_cases, const uint16_t * __restrict sum_121_cases, const uint16_t * __restrict sum_122_cases,
		const uint16_t * __restrict sum_200_cases, const uint16_t * __restrict sum_201_cases, const uint16_t * __restrict sum_202_cases,
		const uint16_t * __restrict sum_210_cases, const uint16_t * __restrict sum_211_cases, const uint16_t * __restrict sum_212_cases,
		const uint16_t * __restrict sum_220_cases, const uint16_t * __restrict sum_221_cases, const uint16_t * __restrict sum_222_cases,

		const float* lgammaTable,
		float* score,
		int snpCfromB,
		float scoreInit,
		int endSnpBlock_idx,
		const float* partialScoresTable,
		bool useLgammaTable_gen0,
		bool useLgammaTable_gen1,
		bool useLgammaTable_gen2);

void scoreFun_skip_x0(

		const uint16_t * __restrict sum_000_controls, const uint16_t * __restrict sum_001_controls,
		const uint16_t * __restrict sum_010_controls, const uint16_t * __restrict sum_011_controls,
		const uint16_t * __restrict sum_100_controls, const uint16_t * __restrict sum_101_controls,
		const uint16_t * __restrict sum_110_controls, const uint16_t * __restrict sum_111_controls,

		const uint16_t * __restrict sum_002_controls, const uint16_t * __restrict sum_012_controls,
		const uint16_t * __restrict sum_020_controls, const uint16_t * __restrict sum_021_controls, const uint16_t * __restrict sum_022_controls,
		const uint16_t * __restrict sum_102_controls, const uint16_t * __restrict sum_112_controls,
		const uint16_t * __restrict sum_120_controls, const uint16_t * __restrict sum_121_controls, const uint16_t * __restrict sum_122_controls,
		const uint16_t * __restrict sum_200_controls, const uint16_t * __restrict sum_201_controls, const uint16_t * __restrict sum_202_controls,
		const uint16_t * __restrict sum_210_controls, const uint16_t * __restrict sum_211_controls, const uint16_t * __restrict sum_212_controls,
		const uint16_t * __restrict sum_220_controls, const uint16_t * __restrict sum_221_controls, const uint16_t * __restrict sum_222_controls,

		const uint16_t * __restrict sum_000_cases, const uint16_t * __restrict sum_001_cases,
		const uint16_t * __restrict sum_010_cases, const uint16_t * __restrict sum_011_cases,
		const uint16_t * __restrict sum_100_cases, const uint16_t * __restrict sum_101_cases,
		const uint16_t * __restrict sum_110_cases, const uint16_t * __restrict sum_111_cases,

		const uint16_t * __restrict sum_002_cases, const uint16_t * __restrict sum_012_cases,
		const uint16_t * __restrict sum_020_cases, const uint16_t * __restrict sum_021_cases, const uint16_t * __restrict sum_022_cases,
		const uint16_t * __restrict sum_102_cases, const uint16_t * __restrict sum_112_cases,
		const uint16_t * __restrict sum_120_cases, const uint16_t * __restrict sum_121_cases, const uint16_t * __restrict sum_122_cases,
		const uint16_t * __restrict sum_200_cases, const uint16_t * __restrict sum_201_cases, const uint16_t * __restrict sum_202_cases,
		const uint16_t * __restrict sum_210_cases, const uint16_t * __restrict sum_211_cases, const uint16_t * __restrict sum_212_cases,
		const uint16_t * __restrict sum_220_cases, const uint16_t * __restrict sum_221_cases, const uint16_t * __restrict sum_222_cases,

		const float* lgammaTable,
		float* score,
		int snpCfromB,
		float scoreInit,
		int endSnpBlock_idx,
		const float* partialScoresTable,
		bool useLgammaTable_gen0,
		bool useLgammaTable_gen1,
		bool useLgammaTable_gen2);

void scoreFun_skip_x1(

		const uint16_t * __restrict sum_000_controls, const uint16_t * __restrict sum_001_controls,
		const uint16_t * __restrict sum_010_controls, const uint16_t * __restrict sum_011_controls,
		const uint16_t * __restrict sum_100_controls, const uint16_t * __restrict sum_101_controls,
		const uint16_t * __restrict sum_110_controls, const uint16_t * __restrict sum_111_controls,

		const uint16_t * __restrict sum_002_controls, const uint16_t * __restrict sum_012_controls,
		const uint16_t * __restrict sum_020_controls, const uint16_t * __restrict sum_021_controls, const uint16_t * __restrict sum_022_controls,
		const uint16_t * __restrict sum_102_controls, const uint16_t * __restrict sum_112_controls,
		const uint16_t * __restrict sum_120_controls, const uint16_t * __restrict sum_121_controls, const uint16_t * __restrict sum_122_controls,
		const uint16_t * __restrict sum_200_controls, const uint16_t * __restrict sum_201_controls, const uint16_t * __restrict sum_202_controls,
		const uint16_t * __restrict sum_210_controls, const uint16_t * __restrict sum_211_controls, const uint16_t * __restrict sum_212_controls,
		const uint16_t * __restrict sum_220_controls, const uint16_t * __restrict sum_221_controls, const uint16_t * __restrict sum_222_controls,

		const uint16_t * __restrict sum_000_cases, const uint16_t * __restrict sum_001_cases,
		const uint16_t * __restrict sum_010_cases, const uint16_t * __restrict sum_011_cases,
		const uint16_t * __restrict sum_100_cases, const uint16_t * __restrict sum_101_cases,
		const uint16_t * __restrict sum_110_cases, const uint16_t * __restrict sum_111_cases,

		const uint16_t * __restrict sum_002_cases, const uint16_t * __restrict sum_012_cases,
		const uint16_t * __restrict sum_020_cases, const uint16_t * __restrict sum_021_cases, const uint16_t * __restrict sum_022_cases,
		const uint16_t * __restrict sum_102_cases, const uint16_t * __restrict sum_112_cases,
		const uint16_t * __restrict sum_120_cases, const uint16_t * __restrict sum_121_cases, const uint16_t * __restrict sum_122_cases,
		const uint16_t * __restrict sum_200_cases, const uint16_t * __restrict sum_201_cases, const uint16_t * __restrict sum_202_cases,
		const uint16_t * __restrict sum_210_cases, const uint16_t * __restrict sum_211_cases, const uint16_t * __restrict sum_212_cases,
		const uint16_t * __restrict sum_220_cases, const uint16_t * __restrict sum_221_cases, const uint16_t * __restrict sum_222_cases,

		const float* lgammaTable,
		float* score,
		int snpCfromB,
		float scoreInit,
		int endSnpBlock_idx,
		const float* partialScoresTable,
		bool useLgammaTable_gen0,
		bool useLgammaTable_gen1,
		bool useLgammaTable_gen2);

void scoreFun_skip_x0_and_x1(

		const uint16_t * __restrict sum_000_controls, const uint16_t * __restrict sum_001_controls,
		const uint16_t * __restrict sum_010_controls, const uint16_t * __restrict sum_011_controls,
		const uint16_t * __restrict sum_100_controls, const uint16_t * __restrict sum_101_controls,
		const uint16_t * __restrict sum_110_controls, const uint16_t * __restrict sum_111_controls,

		const uint16_t * __restrict sum_002_controls, const uint16_t * __restrict sum_012_controls,
		const uint16_t * __restrict sum_020_controls, const uint16_t * __restrict sum_021_controls, const uint16_t * __restrict sum_022_controls,
		const uint16_t * __restrict sum_102_controls, const uint16_t * __restrict sum_112_controls,
		const uint16_t * __restrict sum_120_controls, const uint16_t * __restrict sum_121_controls, const uint16_t * __restrict sum_122_controls,
		const uint16_t * __restrict sum_200_controls, const uint16_t * __restrict sum_201_controls, const uint16_t * __restrict sum_202_controls,
		const uint16_t * __restrict sum_210_controls, const uint16_t * __restrict sum_211_controls, const uint16_t * __restrict sum_212_controls,
		const uint16_t * __restrict sum_220_controls, const uint16_t * __restrict sum_221_controls, const uint16_t * __restrict sum_222_controls,

		const uint16_t * __restrict sum_000_cases, const uint16_t * __restrict sum_001_cases,
		const uint16_t * __restrict sum_010_cases, const uint16_t * __restrict sum_011_cases,
		const uint16_t * __restrict sum_100_cases, const uint16_t * __restrict sum_101_cases,
		const uint16_t * __restrict sum_110_cases, const uint16_t * __restrict sum_111_cases,

		const uint16_t * __restrict sum_002_cases, const uint16_t * __restrict sum_012_cases,
		const uint16_t * __restrict sum_020_cases, const uint16_t * __restrict sum_021_cases, const uint16_t * __restrict sum_022_cases,
		const uint16_t * __restrict sum_102_cases, const uint16_t * __restrict sum_112_cases,
		const uint16_t * __restrict sum_120_cases, const uint16_t * __restrict sum_121_cases, const uint16_t * __restrict sum_122_cases,
		const uint16_t * __restrict sum_200_cases, const uint16_t * __restrict sum_201_cases, const uint16_t * __restrict sum_202_cases,
		const uint16_t * __restrict sum_210_cases, const uint16_t * __restrict sum_211_cases, const uint16_t * __restrict sum_212_cases,
		const uint16_t * __restrict sum_220_cases, const uint16_t * __restrict sum_221_cases, const uint16_t * __restrict sum_222_cases,

		const float* lgammaTable,
		float* score,
		int snpCfromB,
		float scoreInit,
		int endSnpBlock_idx,
		const float* partialScoresTable,
		bool useLgammaTable_gen0,
		bool useLgammaTable_gen1,
		bool useLgammaTable_gen2);

#endif
