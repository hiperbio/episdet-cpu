#ifndef VECTOR_H_
#define VECTOR_H_

#include <stdint.h>

int get_num_vec_lanes();

void vector_loop(
		const uint16_t * __restrict snp_data_X0_Y,
		const uint16_t * __restrict snp_data_X1_Y,
		const uint16_t * __restrict snp_data_X0_Z,
		const uint16_t * __restrict snp_data_X1_Z,

		uint16_t * __restrict sum_000, uint16_t * __restrict sum_001,
		uint16_t * __restrict sum_010, uint16_t * __restrict sum_011,
		uint16_t * __restrict sum_100, uint16_t * __restrict sum_101,
		uint16_t * __restrict sum_110, uint16_t * __restrict sum_111,

		uint16_t * __restrict sum_002, uint16_t * __restrict sum_012,
		uint16_t * __restrict sum_020, uint16_t * __restrict sum_021, uint16_t * __restrict sum_022,
		uint16_t * __restrict sum_102, uint16_t * __restrict sum_112,
		uint16_t * __restrict sum_120, uint16_t * __restrict sum_121, uint16_t * __restrict sum_122,
		uint16_t * __restrict sum_200, uint16_t * __restrict sum_201, uint16_t * __restrict sum_202,
		uint16_t * __restrict sum_210, uint16_t * __restrict sum_211, uint16_t * __restrict sum_212,
		uint16_t * __restrict sum_220, uint16_t * __restrict sum_221, uint16_t * __restrict sum_222,

		const uint16_t * __restrict contTab2wayControls_XY, const uint16_t * __restrict contTab2wayControls_XZ, const uint16_t * __restrict contTab2wayControls_YZ,
		int countPacksGen0, int countPacksGen1,
		int numSnps,
		int snp_X,
		int snp_Y,
		int snp_Z_from_Y);

void vector_loop_skip_x0(
		const uint16_t * __restrict snp_data_X0_Y,
		const uint16_t * __restrict snp_data_X1_Y,
		const uint16_t * __restrict snp_data_X0_Z,
		const uint16_t * __restrict snp_data_X1_Z,

		uint16_t * __restrict sum_000, uint16_t * __restrict sum_001,
		uint16_t * __restrict sum_010, uint16_t * __restrict sum_011,
		uint16_t * __restrict sum_100, uint16_t * __restrict sum_101,
		uint16_t * __restrict sum_110, uint16_t * __restrict sum_111,

		uint16_t * __restrict sum_002, uint16_t * __restrict sum_012,
		uint16_t * __restrict sum_020, uint16_t * __restrict sum_021, uint16_t * __restrict sum_022,
		uint16_t * __restrict sum_102, uint16_t * __restrict sum_112,
		uint16_t * __restrict sum_120, uint16_t * __restrict sum_121, uint16_t * __restrict sum_122,
		uint16_t * __restrict sum_200, uint16_t * __restrict sum_201, uint16_t * __restrict sum_202,
		uint16_t * __restrict sum_210, uint16_t * __restrict sum_211, uint16_t * __restrict sum_212,
		uint16_t * __restrict sum_220, uint16_t * __restrict sum_221, uint16_t * __restrict sum_222,

		const uint16_t * __restrict contTab2wayControls_XY, const uint16_t * __restrict contTab2wayControls_XZ, const uint16_t * __restrict contTab2wayControls_YZ,
		int countPacksGen0, int countPacksGen1,
		int numSnps,
		int snp_X,
		int snp_Y,
		int snp_Z_from_Y);

void vector_loop_skip_x1(
		const uint16_t * __restrict snp_data_X0_Y,
		const uint16_t * __restrict snp_data_X1_Y,
		const uint16_t * __restrict snp_data_X0_Z,
		const uint16_t * __restrict snp_data_X1_Z,

		uint16_t * __restrict sum_000, uint16_t * __restrict sum_001,
		uint16_t * __restrict sum_010, uint16_t * __restrict sum_011,
		uint16_t * __restrict sum_100, uint16_t * __restrict sum_101,
		uint16_t * __restrict sum_110, uint16_t * __restrict sum_111,

		uint16_t * __restrict sum_002, uint16_t * __restrict sum_012,
		uint16_t * __restrict sum_020, uint16_t * __restrict sum_021, uint16_t * __restrict sum_022,
		uint16_t * __restrict sum_102, uint16_t * __restrict sum_112,
		uint16_t * __restrict sum_120, uint16_t * __restrict sum_121, uint16_t * __restrict sum_122,
		uint16_t * __restrict sum_200, uint16_t * __restrict sum_201, uint16_t * __restrict sum_202,
		uint16_t * __restrict sum_210, uint16_t * __restrict sum_211, uint16_t * __restrict sum_212,
		uint16_t * __restrict sum_220, uint16_t * __restrict sum_221, uint16_t * __restrict sum_222,

		const uint16_t * __restrict contTab2wayControls_XY, const uint16_t * __restrict contTab2wayControls_XZ, const uint16_t * __restrict contTab2wayControls_YZ,
		int countPacksGen0, int countPacksGen1,
		int numSnps,
		int snp_X,
		int snp_Y,
		int snp_Z_from_Y);

void vector_loop_skip_x0_and_x1(

		const uint16_t * __restrict snp_data_X0_Y,
		const uint16_t * __restrict snp_data_X1_Y,
		const uint16_t * __restrict snp_data_X0_Z,
		const uint16_t * __restrict snp_data_X1_Z,

		uint16_t * __restrict sum_000, uint16_t * __restrict sum_001,
		uint16_t * __restrict sum_010, uint16_t * __restrict sum_011,
		uint16_t * __restrict sum_100, uint16_t * __restrict sum_101,
		uint16_t * __restrict sum_110, uint16_t * __restrict sum_111,

		uint16_t * __restrict sum_002, uint16_t * __restrict sum_012,
		uint16_t * __restrict sum_020, uint16_t * __restrict sum_021, uint16_t * __restrict sum_022,
		uint16_t * __restrict sum_102, uint16_t * __restrict sum_112,
		uint16_t * __restrict sum_120, uint16_t * __restrict sum_121, uint16_t * __restrict sum_122,
		uint16_t * __restrict sum_200, uint16_t * __restrict sum_201, uint16_t * __restrict sum_202,
		uint16_t * __restrict sum_210, uint16_t * __restrict sum_211, uint16_t * __restrict sum_212,
		uint16_t * __restrict sum_220, uint16_t * __restrict sum_221, uint16_t * __restrict sum_222,

		const uint16_t * __restrict contTab2wayControls_XY, const uint16_t * __restrict contTab2wayControls_XZ, const uint16_t * __restrict contTab2wayControls_YZ,
		int countPacksGen0, int countPacksGen1,
		int numSnps,
		int snp_X,
		int snp_Y,
		int snp_Z_from_Y);

#endif

