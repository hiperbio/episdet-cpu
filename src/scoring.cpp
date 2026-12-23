#include "scoring.hpp"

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
		bool useLgammaTable_gen2) {

	if(useLgammaTable_gen0) {	

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit; 

			score[snp_C] += lgammaTable[sum_000_controls[snp_C] + sum_000_cases[snp_C] + 1] - lgammaTable[sum_000_controls[snp_C]] - lgammaTable[sum_000_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_001_controls[snp_C] + sum_001_cases[snp_C] + 1] - lgammaTable[sum_001_controls[snp_C]] - lgammaTable[sum_001_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_002_controls[snp_C] + sum_002_cases[snp_C] + 1] - lgammaTable[sum_002_controls[snp_C]] - lgammaTable[sum_002_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_010_controls[snp_C] + sum_010_cases[snp_C] + 1] - lgammaTable[sum_010_controls[snp_C]] - lgammaTable[sum_010_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_011_controls[snp_C] + sum_011_cases[snp_C] + 1] - lgammaTable[sum_011_controls[snp_C]] - lgammaTable[sum_011_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_012_controls[snp_C] + sum_012_cases[snp_C] + 1] - lgammaTable[sum_012_controls[snp_C]] - lgammaTable[sum_012_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_020_controls[snp_C] + sum_020_cases[snp_C] + 1] - lgammaTable[sum_020_controls[snp_C]] - lgammaTable[sum_020_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_021_controls[snp_C] + sum_021_cases[snp_C] + 1] - lgammaTable[sum_021_controls[snp_C]] - lgammaTable[sum_021_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_022_controls[snp_C] + sum_022_cases[snp_C] + 1] - lgammaTable[sum_022_controls[snp_C]] - lgammaTable[sum_022_cases[snp_C]];
		}
	}
	else {
		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;

			score[snp_C] += partialScoresTable[sum_000_controls[snp_C] * MAX_COUNT + sum_000_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_001_controls[snp_C] * MAX_COUNT + sum_001_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_002_controls[snp_C] * MAX_COUNT + sum_002_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_010_controls[snp_C] * MAX_COUNT + sum_010_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_011_controls[snp_C] * MAX_COUNT + sum_011_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_012_controls[snp_C] * MAX_COUNT + sum_012_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_020_controls[snp_C] * MAX_COUNT + sum_020_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_021_controls[snp_C] * MAX_COUNT + sum_021_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_022_controls[snp_C] * MAX_COUNT + sum_022_cases[snp_C]];

		}
	}

	if(useLgammaTable_gen1) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += lgammaTable[sum_100_controls[snp_C] + sum_100_cases[snp_C] + 1] - lgammaTable[sum_100_controls[snp_C]] - lgammaTable[sum_100_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_101_controls[snp_C] + sum_101_cases[snp_C] + 1] - lgammaTable[sum_101_controls[snp_C]] - lgammaTable[sum_101_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_102_controls[snp_C] + sum_102_cases[snp_C] + 1] - lgammaTable[sum_102_controls[snp_C]] - lgammaTable[sum_102_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_110_controls[snp_C] + sum_110_cases[snp_C] + 1] - lgammaTable[sum_110_controls[snp_C]] - lgammaTable[sum_110_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_111_controls[snp_C] + sum_111_cases[snp_C] + 1] - lgammaTable[sum_111_controls[snp_C]] - lgammaTable[sum_111_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_112_controls[snp_C] + sum_112_cases[snp_C] + 1] - lgammaTable[sum_112_controls[snp_C]] - lgammaTable[sum_112_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_120_controls[snp_C] + sum_120_cases[snp_C] + 1] - lgammaTable[sum_120_controls[snp_C]] - lgammaTable[sum_120_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_121_controls[snp_C] + sum_121_cases[snp_C] + 1] - lgammaTable[sum_121_controls[snp_C]] - lgammaTable[sum_121_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_122_controls[snp_C] + sum_122_cases[snp_C] + 1] - lgammaTable[sum_122_controls[snp_C]] - lgammaTable[sum_122_cases[snp_C]];
		}
	}
	else {
		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += partialScoresTable[sum_100_controls[snp_C] * MAX_COUNT + sum_100_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_101_controls[snp_C] * MAX_COUNT + sum_101_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_102_controls[snp_C] * MAX_COUNT + sum_102_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_110_controls[snp_C] * MAX_COUNT + sum_110_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_111_controls[snp_C] * MAX_COUNT + sum_111_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_112_controls[snp_C] * MAX_COUNT + sum_112_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_120_controls[snp_C] * MAX_COUNT + sum_120_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_121_controls[snp_C] * MAX_COUNT + sum_121_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_122_controls[snp_C] * MAX_COUNT + sum_122_cases[snp_C]];
		}
	}
	if(useLgammaTable_gen2) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += lgammaTable[sum_200_controls[snp_C] + sum_200_cases[snp_C] + 1] - lgammaTable[sum_200_controls[snp_C]] - lgammaTable[sum_200_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_201_controls[snp_C] + sum_201_cases[snp_C] + 1] - lgammaTable[sum_201_controls[snp_C]] - lgammaTable[sum_201_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_202_controls[snp_C] + sum_202_cases[snp_C] + 1] - lgammaTable[sum_202_controls[snp_C]] - lgammaTable[sum_202_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_210_controls[snp_C] + sum_210_cases[snp_C] + 1] - lgammaTable[sum_210_controls[snp_C]] - lgammaTable[sum_210_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_211_controls[snp_C] + sum_211_cases[snp_C] + 1] - lgammaTable[sum_211_controls[snp_C]] - lgammaTable[sum_211_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_212_controls[snp_C] + sum_212_cases[snp_C] + 1] - lgammaTable[sum_212_controls[snp_C]] - lgammaTable[sum_212_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_220_controls[snp_C] + sum_220_cases[snp_C] + 1] - lgammaTable[sum_220_controls[snp_C]] - lgammaTable[sum_220_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_221_controls[snp_C] + sum_221_cases[snp_C] + 1] - lgammaTable[sum_221_controls[snp_C]] - lgammaTable[sum_221_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_222_controls[snp_C] + sum_222_cases[snp_C] + 1] - lgammaTable[sum_222_controls[snp_C]] - lgammaTable[sum_222_cases[snp_C]];
		}
	}
	else {	

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += partialScoresTable[sum_200_controls[snp_C] * MAX_COUNT + sum_200_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_201_controls[snp_C] * MAX_COUNT + sum_201_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_202_controls[snp_C] * MAX_COUNT + sum_202_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_210_controls[snp_C] * MAX_COUNT + sum_210_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_211_controls[snp_C] * MAX_COUNT + sum_211_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_212_controls[snp_C] * MAX_COUNT + sum_212_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_220_controls[snp_C] * MAX_COUNT + sum_220_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_221_controls[snp_C] * MAX_COUNT + sum_221_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_222_controls[snp_C] * MAX_COUNT + sum_222_cases[snp_C]];
		}

	}
}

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
		bool useLgammaTable_gen2) {

	if(useLgammaTable_gen1) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;	

			score[snp_C] += lgammaTable[sum_100_controls[snp_C] + sum_100_cases[snp_C] + 1] - lgammaTable[sum_100_controls[snp_C]] - lgammaTable[sum_100_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_101_controls[snp_C] + sum_101_cases[snp_C] + 1] - lgammaTable[sum_101_controls[snp_C]] - lgammaTable[sum_101_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_102_controls[snp_C] + sum_102_cases[snp_C] + 1] - lgammaTable[sum_102_controls[snp_C]] - lgammaTable[sum_102_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_110_controls[snp_C] + sum_110_cases[snp_C] + 1] - lgammaTable[sum_110_controls[snp_C]] - lgammaTable[sum_110_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_111_controls[snp_C] + sum_111_cases[snp_C] + 1] - lgammaTable[sum_111_controls[snp_C]] - lgammaTable[sum_111_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_112_controls[snp_C] + sum_112_cases[snp_C] + 1] - lgammaTable[sum_112_controls[snp_C]] - lgammaTable[sum_112_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_120_controls[snp_C] + sum_120_cases[snp_C] + 1] - lgammaTable[sum_120_controls[snp_C]] - lgammaTable[sum_120_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_121_controls[snp_C] + sum_121_cases[snp_C] + 1] - lgammaTable[sum_121_controls[snp_C]] - lgammaTable[sum_121_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_122_controls[snp_C] + sum_122_cases[snp_C] + 1] - lgammaTable[sum_122_controls[snp_C]] - lgammaTable[sum_122_cases[snp_C]];
		}
	}
	else {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit; 

			score[snp_C] += partialScoresTable[sum_100_controls[snp_C] * MAX_COUNT + sum_100_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_101_controls[snp_C] * MAX_COUNT + sum_101_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_102_controls[snp_C] * MAX_COUNT + sum_102_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_110_controls[snp_C] * MAX_COUNT + sum_110_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_111_controls[snp_C] * MAX_COUNT + sum_111_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_112_controls[snp_C] * MAX_COUNT + sum_112_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_120_controls[snp_C] * MAX_COUNT + sum_120_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_121_controls[snp_C] * MAX_COUNT + sum_121_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_122_controls[snp_C] * MAX_COUNT + sum_122_cases[snp_C]];

		}
	}

	if(useLgammaTable_gen2) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += lgammaTable[sum_200_controls[snp_C] + sum_200_cases[snp_C] + 1] - lgammaTable[sum_200_controls[snp_C]] - lgammaTable[sum_200_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_201_controls[snp_C] + sum_201_cases[snp_C] + 1] - lgammaTable[sum_201_controls[snp_C]] - lgammaTable[sum_201_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_202_controls[snp_C] + sum_202_cases[snp_C] + 1] - lgammaTable[sum_202_controls[snp_C]] - lgammaTable[sum_202_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_210_controls[snp_C] + sum_210_cases[snp_C] + 1] - lgammaTable[sum_210_controls[snp_C]] - lgammaTable[sum_210_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_211_controls[snp_C] + sum_211_cases[snp_C] + 1] - lgammaTable[sum_211_controls[snp_C]] - lgammaTable[sum_211_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_212_controls[snp_C] + sum_212_cases[snp_C] + 1] - lgammaTable[sum_212_controls[snp_C]] - lgammaTable[sum_212_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_220_controls[snp_C] + sum_220_cases[snp_C] + 1] - lgammaTable[sum_220_controls[snp_C]] - lgammaTable[sum_220_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_221_controls[snp_C] + sum_221_cases[snp_C] + 1] - lgammaTable[sum_221_controls[snp_C]] - lgammaTable[sum_221_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_222_controls[snp_C] + sum_222_cases[snp_C] + 1] - lgammaTable[sum_222_controls[snp_C]] - lgammaTable[sum_222_cases[snp_C]];

		}
	}

	else {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += partialScoresTable[sum_200_controls[snp_C] * MAX_COUNT + sum_200_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_201_controls[snp_C] * MAX_COUNT + sum_201_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_202_controls[snp_C] * MAX_COUNT + sum_202_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_210_controls[snp_C] * MAX_COUNT + sum_210_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_211_controls[snp_C] * MAX_COUNT + sum_211_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_212_controls[snp_C] * MAX_COUNT + sum_212_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_220_controls[snp_C] * MAX_COUNT + sum_220_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_221_controls[snp_C] * MAX_COUNT + sum_221_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_222_controls[snp_C] * MAX_COUNT + sum_222_cases[snp_C]];

		}
	}
}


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
		bool useLgammaTable_gen2) {

	if(useLgammaTable_gen0) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;	

			score[snp_C] += lgammaTable[sum_000_controls[snp_C] + sum_000_cases[snp_C] + 1] - lgammaTable[sum_000_controls[snp_C]] - lgammaTable[sum_000_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_001_controls[snp_C] + sum_001_cases[snp_C] + 1] - lgammaTable[sum_001_controls[snp_C]] - lgammaTable[sum_001_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_002_controls[snp_C] + sum_002_cases[snp_C] + 1] - lgammaTable[sum_002_controls[snp_C]] - lgammaTable[sum_002_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_010_controls[snp_C] + sum_010_cases[snp_C] + 1] - lgammaTable[sum_010_controls[snp_C]] - lgammaTable[sum_010_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_011_controls[snp_C] + sum_011_cases[snp_C] + 1] - lgammaTable[sum_011_controls[snp_C]] - lgammaTable[sum_011_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_012_controls[snp_C] + sum_012_cases[snp_C] + 1] - lgammaTable[sum_012_controls[snp_C]] - lgammaTable[sum_012_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_020_controls[snp_C] + sum_020_cases[snp_C] + 1] - lgammaTable[sum_020_controls[snp_C]] - lgammaTable[sum_020_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_021_controls[snp_C] + sum_021_cases[snp_C] + 1] - lgammaTable[sum_021_controls[snp_C]] - lgammaTable[sum_021_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_022_controls[snp_C] + sum_022_cases[snp_C] + 1] - lgammaTable[sum_022_controls[snp_C]] - lgammaTable[sum_022_cases[snp_C]];

		}
	}
	else {
		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;       

			score[snp_C] += partialScoresTable[sum_000_controls[snp_C] * MAX_COUNT + sum_000_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_001_controls[snp_C] * MAX_COUNT + sum_001_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_002_controls[snp_C] * MAX_COUNT + sum_002_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_010_controls[snp_C] * MAX_COUNT + sum_010_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_011_controls[snp_C] * MAX_COUNT + sum_011_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_012_controls[snp_C] * MAX_COUNT + sum_012_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_020_controls[snp_C] * MAX_COUNT + sum_020_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_021_controls[snp_C] * MAX_COUNT + sum_021_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_022_controls[snp_C] * MAX_COUNT + sum_022_cases[snp_C]];

		}
	}
	if(useLgammaTable_gen2) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += lgammaTable[sum_200_controls[snp_C] + sum_200_cases[snp_C] + 1] - lgammaTable[sum_200_controls[snp_C]] - lgammaTable[sum_200_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_201_controls[snp_C] + sum_201_cases[snp_C] + 1] - lgammaTable[sum_201_controls[snp_C]] - lgammaTable[sum_201_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_202_controls[snp_C] + sum_202_cases[snp_C] + 1] - lgammaTable[sum_202_controls[snp_C]] - lgammaTable[sum_202_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_210_controls[snp_C] + sum_210_cases[snp_C] + 1] - lgammaTable[sum_210_controls[snp_C]] - lgammaTable[sum_210_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_211_controls[snp_C] + sum_211_cases[snp_C] + 1] - lgammaTable[sum_211_controls[snp_C]] - lgammaTable[sum_211_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_212_controls[snp_C] + sum_212_cases[snp_C] + 1] - lgammaTable[sum_212_controls[snp_C]] - lgammaTable[sum_212_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_220_controls[snp_C] + sum_220_cases[snp_C] + 1] - lgammaTable[sum_220_controls[snp_C]] - lgammaTable[sum_220_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_221_controls[snp_C] + sum_221_cases[snp_C] + 1] - lgammaTable[sum_221_controls[snp_C]] - lgammaTable[sum_221_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_222_controls[snp_C] + sum_222_cases[snp_C] + 1] - lgammaTable[sum_222_controls[snp_C]] - lgammaTable[sum_222_cases[snp_C]];

		}
	}
	else {
		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] += partialScoresTable[sum_200_controls[snp_C] * MAX_COUNT + sum_200_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_201_controls[snp_C] * MAX_COUNT + sum_201_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_202_controls[snp_C] * MAX_COUNT + sum_202_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_210_controls[snp_C] * MAX_COUNT + sum_210_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_211_controls[snp_C] * MAX_COUNT + sum_211_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_212_controls[snp_C] * MAX_COUNT + sum_212_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_220_controls[snp_C] * MAX_COUNT + sum_220_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_221_controls[snp_C] * MAX_COUNT + sum_221_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_222_controls[snp_C] * MAX_COUNT + sum_222_cases[snp_C]];
		}
	}
}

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
		bool useLgammaTable_gen2) {

	if(useLgammaTable_gen2) {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;	

			score[snp_C] += lgammaTable[sum_200_controls[snp_C] + sum_200_cases[snp_C] + 1] - lgammaTable[sum_200_controls[snp_C]] - lgammaTable[sum_200_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_201_controls[snp_C] + sum_201_cases[snp_C] + 1] - lgammaTable[sum_201_controls[snp_C]] - lgammaTable[sum_201_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_202_controls[snp_C] + sum_202_cases[snp_C] + 1] - lgammaTable[sum_202_controls[snp_C]] - lgammaTable[sum_202_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_210_controls[snp_C] + sum_210_cases[snp_C] + 1] - lgammaTable[sum_210_controls[snp_C]] - lgammaTable[sum_210_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_211_controls[snp_C] + sum_211_cases[snp_C] + 1] - lgammaTable[sum_211_controls[snp_C]] - lgammaTable[sum_211_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_212_controls[snp_C] + sum_212_cases[snp_C] + 1] - lgammaTable[sum_212_controls[snp_C]] - lgammaTable[sum_212_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_220_controls[snp_C] + sum_220_cases[snp_C] + 1] - lgammaTable[sum_220_controls[snp_C]] - lgammaTable[sum_220_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_221_controls[snp_C] + sum_221_cases[snp_C] + 1] - lgammaTable[sum_221_controls[snp_C]] - lgammaTable[sum_221_cases[snp_C]];
			score[snp_C] += lgammaTable[sum_222_controls[snp_C] + sum_222_cases[snp_C] + 1] - lgammaTable[sum_222_controls[snp_C]] - lgammaTable[sum_222_cases[snp_C]];



		}
	}
	else {

		#pragma omp simd 
		for(int snp_C = snpCfromB; snp_C < endSnpBlock_idx; snp_C++) {

			score[snp_C] = scoreInit;       

			score[snp_C] += partialScoresTable[sum_200_controls[snp_C] * MAX_COUNT + sum_200_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_201_controls[snp_C] * MAX_COUNT + sum_201_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_202_controls[snp_C] * MAX_COUNT + sum_202_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_210_controls[snp_C] * MAX_COUNT + sum_210_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_211_controls[snp_C] * MAX_COUNT + sum_211_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_212_controls[snp_C] * MAX_COUNT + sum_212_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_220_controls[snp_C] * MAX_COUNT + sum_220_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_221_controls[snp_C] * MAX_COUNT + sum_221_cases[snp_C]];
			score[snp_C] += partialScoresTable[sum_222_controls[snp_C] * MAX_COUNT + sum_222_cases[snp_C]];

		}
	}

}
