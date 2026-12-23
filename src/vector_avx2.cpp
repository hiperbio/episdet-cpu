#include "vector.hpp"

#include <immintrin.h>

/* Number of 16-bit lanes per 256-bit vector */
int get_num_vec_lanes() {
	return 16;
}

static inline __m256i popcount16_avx2(__m256i x) {

	// Lookup table with 4-bit population counts 
	const __m256i lut = _mm256_setr_epi8(
			0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
			0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
			);

	const __m256i mask_lo = _mm256_set1_epi8(0x0F);
	const __m256i mask_hi = _mm256_set1_epi8((char)0xF0);

	// Determines per-byte population counts
	__m256i low_nibbles = _mm256_and_si256(x, mask_lo);
	__m256i high_nibbles = _mm256_and_si256(x, mask_hi);
	high_nibbles = _mm256_srli_epi16(high_nibbles, 4);     
	high_nibbles = _mm256_and_si256(high_nibbles, mask_lo);

	__m256i pop_low = _mm256_shuffle_epi8(lut, low_nibbles);
	__m256i pop_high = _mm256_shuffle_epi8(lut, high_nibbles);
	__m256i pop_byte = _mm256_add_epi8(pop_low, pop_high);

	// Produces into 16 x 16-bit pair sums
	const __m256i ones = _mm256_set1_epi8(1);
	__m256i pop16 = _mm256_maddubs_epi16(pop_byte, ones);

	return pop16;
}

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
		int snp_Z_from_Y)
{	
	int vl = get_num_vec_lanes();

	int numSnpBlocks = B_SIZE / vl;

	int snp_Y_divByVL = snp_Y / vl;
	int snp_Y_remVL = snp_Y % vl;

	// Pack strides
	int pack_stride0 = countPacksGen0 * vl;
	int pack_stride1 = countPacksGen1 * vl;

	int dataX0_1_offset = numSnpBlocks * pack_stride0;
	int dataX1_1_offset = numSnpBlocks * pack_stride1;

	// Data pointers
	const uint16_t * __restrict dataX0_0_Y = snp_data_X0_Y + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX0_1_Y = snp_data_X0_Y + dataX0_1_offset + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_0_Y = snp_data_X1_Y + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_1_Y = snp_data_X1_Y + dataX1_1_offset + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;

	// Base pointers 
	const uint16_t * __restrict dataX0_0_Z_base = snp_data_X0_Z;
	const uint16_t * __restrict dataX0_1_Z_base = snp_data_X0_Z + dataX0_1_offset;
	const uint16_t * __restrict dataX1_0_Z_base = snp_data_X1_Z;
	const uint16_t * __restrict dataX1_1_Z_base = snp_data_X1_Z + dataX1_1_offset;

	int table_size = B_SIZE * B_SIZE; 

	// XY
	const uint16_t * __restrict row0_XY = contTab2wayControls_XY;
	const uint16_t * __restrict row1_XY = row0_XY + table_size;
	const uint16_t * __restrict row2_XY = row1_XY + table_size;
	const uint16_t * __restrict row3_XY = row2_XY + table_size;
	const uint16_t * __restrict row4_XY = row3_XY + table_size;
	const uint16_t * __restrict row5_XY = row4_XY + table_size;
	const uint16_t * __restrict row6_XY = row5_XY + table_size;
	const uint16_t * __restrict row7_XY = row6_XY + table_size;
	const uint16_t * __restrict row8_XY = row7_XY + table_size;

	// XZ
	const uint16_t * __restrict row0_XZ = contTab2wayControls_XZ;
	const uint16_t * __restrict row1_XZ = row0_XZ + table_size;
	const uint16_t * __restrict row2_XZ = row1_XZ + table_size;
	const uint16_t * __restrict row3_XZ = row2_XZ + table_size;
	const uint16_t * __restrict row4_XZ = row3_XZ + table_size;
	const uint16_t * __restrict row5_XZ = row4_XZ + table_size;
	const uint16_t * __restrict row6_XZ = row5_XZ + table_size;
	const uint16_t * __restrict row7_XZ = row6_XZ + table_size;
	const uint16_t * __restrict row8_XZ = row7_XZ + table_size;

	// YZ
	const uint16_t * __restrict row0_YZ = contTab2wayControls_YZ;
	const uint16_t * __restrict row1_YZ = row0_YZ + table_size;
	const uint16_t * __restrict row2_YZ = row1_YZ + table_size;
	const uint16_t * __restrict row3_YZ = row2_YZ + table_size;
	const uint16_t * __restrict row4_YZ = row3_YZ + table_size;
	const uint16_t * __restrict row5_YZ = row4_YZ + table_size;
	const uint16_t * __restrict row6_YZ = row5_YZ + table_size;
	const uint16_t * __restrict row7_YZ = row6_YZ + table_size;
	const uint16_t * __restrict row8_YZ = row7_YZ + table_size;

	uint32_t base_X = snp_X * B_SIZE;
	uint32_t base_Y = snp_Y * B_SIZE;

	// Pre-loads invariant two-way values
	uint16_t twoWay_002 = row0_XY[base_X + snp_Y];
	uint16_t twoWay_012 = row1_XY[base_X + snp_Y];
	uint16_t twoWay_022 = row2_XY[base_X + snp_Y];
	uint16_t twoWay_102 = row3_XY[base_X + snp_Y];
	uint16_t twoWay_112 = row4_XY[base_X + snp_Y];
	uint16_t twoWay_122 = row5_XY[base_X + snp_Y];
	uint16_t twoWay_202 = row6_XY[base_X + snp_Y];
	uint16_t twoWay_212 = row7_XY[base_X + snp_Y];
	uint16_t twoWay_222 = row8_XY[base_X + snp_Y];

	int first_block = snp_Z_from_Y / vl;

	const __m256i vzero = _mm256_setzero_si256();

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		int snp_Z_divByVL = snp_Z / vl;
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 16 x 16-bit lanes
		__m256i s000 = vzero, s001 = vzero, s010 = vzero, s011 = vzero;
		__m256i s100 = vzero, s101 = vzero, s110 = vzero, s111 = vzero;

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes first genotype
		for (int block_i = 0; block_i < countPacksGen0; block_i++) {
			int sample_i = block_i * vl;

			uint16_t snp_Y0 = dataX0_0_Y[sample_i];
			uint16_t snp_Y1 = dataX0_1_Y[sample_i];
			__m256i vY0 = _mm256_set1_epi16(snp_Y0);
			__m256i vY1 = _mm256_set1_epi16(snp_Y1);
			__m256i vZ0 = _mm256_loadu_si256((const __m256i*)(dataX0_0_Z + sample_i));
			__m256i vZ1 = _mm256_loadu_si256((const __m256i*)(dataX0_1_Z + sample_i));

			__m256i and0 = _mm256_and_si256(vY0, vZ0);
			__m256i and1 = _mm256_and_si256(vY0, vZ1);
			__m256i and2 = _mm256_and_si256(vY1, vZ0);
			__m256i and3 = _mm256_and_si256(vY1, vZ1);
			__m256i pc0 = popcount16_avx2(and0);
			__m256i pc1 = popcount16_avx2(and1);
			__m256i pc2 = popcount16_avx2(and2);
			__m256i pc3 = popcount16_avx2(and3);

			s000 = _mm256_add_epi16(s000, pc0);
			s001 = _mm256_add_epi16(s001, pc1);
			s010 = _mm256_add_epi16(s010, pc2);
			s011 = _mm256_add_epi16(s011, pc3);
		}

		// Processes second genotype
		for (int block_i = 0; block_i < countPacksGen1; block_i++) {
			int sample_i = block_i * vl;

			uint16_t snp_Y0 = dataX1_0_Y[sample_i];
			uint16_t snp_Y1 = dataX1_1_Y[sample_i];
			__m256i vY0 = _mm256_set1_epi16(snp_Y0);
			__m256i vY1 = _mm256_set1_epi16(snp_Y1);

			__m256i vZ0 = _mm256_loadu_si256((const __m256i*)(dataX1_0_Z + sample_i));
			__m256i vZ1 = _mm256_loadu_si256((const __m256i*)(dataX1_1_Z + sample_i));

			__m256i and0 = _mm256_and_si256(vY0, vZ0);
			__m256i and1 = _mm256_and_si256(vY0, vZ1);
			__m256i and2 = _mm256_and_si256(vY1, vZ0);
			__m256i and3 = _mm256_and_si256(vY1, vZ1);

			__m256i pc0 = popcount16_avx2(and0);
			__m256i pc1 = popcount16_avx2(and1);
			__m256i pc2 = popcount16_avx2(and2);
			__m256i pc3 = popcount16_avx2(and3);

			s100 = _mm256_add_epi16(s100, pc0);
			s101 = _mm256_add_epi16(s101, pc1);
			s110 = _mm256_add_epi16(s110, pc2);
			s111 = _mm256_add_epi16(s111, pc3);
		}

		// Prepares two-way genotype counts as vectors
		__m256i vTwo002 = _mm256_set1_epi16(twoWay_002);
		__m256i vTwo012 = _mm256_set1_epi16(twoWay_012);
		__m256i vTwo102 = _mm256_set1_epi16(twoWay_102);
		__m256i vTwo112 = _mm256_set1_epi16(twoWay_112);
		__m256i vTwo022 = _mm256_set1_epi16(twoWay_022);
		__m256i vTwo122 = _mm256_set1_epi16(twoWay_122);
		__m256i vTwo202 = _mm256_set1_epi16(twoWay_202);
		__m256i vTwo212 = _mm256_set1_epi16(twoWay_212);
		__m256i vTwo222 = _mm256_set1_epi16(twoWay_222);


		// Inference of counts for genotypes having only the third SNP with the third genotype
		__m256i d002 = _mm256_sub_epi16(vTwo002, _mm256_add_epi16(s000, s001));
		__m256i d012 = _mm256_sub_epi16(vTwo012, _mm256_add_epi16(s010, s011));
		__m256i d102 = _mm256_sub_epi16(vTwo102, _mm256_add_epi16(s100, s101));
		__m256i d112 = _mm256_sub_epi16(vTwo112, _mm256_add_epi16(s110, s111));
		_mm256_storeu_si256((__m256i*)&sum_002[snp_Z], d002);
		_mm256_storeu_si256((__m256i*)&sum_012[snp_Z], d012);
		_mm256_storeu_si256((__m256i*)&sum_102[snp_Z], d102);
		_mm256_storeu_si256((__m256i*)&sum_112[snp_Z], d112);


		// Inference of counts for genotypes {0,2,:} using counts for second-order genotypes including SNPs X and Z  
		{
			__m256i vTW020 = _mm256_loadu_si256((const __m256i*)(row0_XZ + base_X + snp_Z));
			__m256i d020 = _mm256_sub_epi16(vTW020, _mm256_add_epi16(s000, s010));
			_mm256_storeu_si256((__m256i*)&sum_020[snp_Z], d020);

			__m256i vTW021 = _mm256_loadu_si256((const __m256i*)(row1_XZ + base_X + snp_Z));
			__m256i d021 = _mm256_sub_epi16(vTW021, _mm256_add_epi16(s001, s011));
			_mm256_storeu_si256((__m256i*)&sum_021[snp_Z], d021);

			__m256i d022 = _mm256_sub_epi16(vTwo022, _mm256_add_epi16(d020, d021));
			_mm256_storeu_si256((__m256i*)&sum_022[snp_Z], d022);
		}

		// Inference of counts for genotypes {1,2,:} using counts for second-order genotypes including SNPs X and Z  
		{
			__m256i vTW120 = _mm256_loadu_si256((const __m256i*)(row3_XZ + base_X + snp_Z));
			__m256i d120 = _mm256_sub_epi16(vTW120, _mm256_add_epi16(s100, s110));
			_mm256_storeu_si256((__m256i*)&sum_120[snp_Z], d120);

			__m256i vTW121 = _mm256_loadu_si256((const __m256i*)(row4_XZ + base_X + snp_Z));
			__m256i d121 = _mm256_sub_epi16(vTW121, _mm256_add_epi16(s101, s111));
			_mm256_storeu_si256((__m256i*)&sum_121[snp_Z], d121);

			__m256i d122 = _mm256_sub_epi16(vTwo122, _mm256_add_epi16(d120, d121));
			_mm256_storeu_si256((__m256i*)&sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW200 = _mm256_loadu_si256((const __m256i*)(row0_YZ + base_Y + snp_Z));
			__m256i d200 = _mm256_sub_epi16(vTW200, _mm256_add_epi16(s000, s100));
			_mm256_storeu_si256((__m256i*)&sum_200[snp_Z], d200);

			__m256i vTW201 = _mm256_loadu_si256((const __m256i*)(row1_YZ + base_Y + snp_Z));
			__m256i d201 = _mm256_sub_epi16(vTW201, _mm256_add_epi16(s001, s101));
			_mm256_storeu_si256((__m256i*)&sum_201[snp_Z], d201);

			__m256i d202 = _mm256_sub_epi16(vTwo202, _mm256_add_epi16(d200, d201));
			_mm256_storeu_si256((__m256i*)&sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW210 = _mm256_loadu_si256((const __m256i*)(row3_YZ + base_Y + snp_Z));
			__m256i d210 = _mm256_sub_epi16(vTW210, _mm256_add_epi16(s010, s110));
			_mm256_storeu_si256((__m256i*)&sum_210[snp_Z], d210);

			__m256i vTW211 = _mm256_loadu_si256((const __m256i*)(row4_YZ + base_Y + snp_Z));
			__m256i d211 = _mm256_sub_epi16(vTW211, _mm256_add_epi16(s011, s111));
			_mm256_storeu_si256((__m256i*)&sum_211[snp_Z], d211);

			__m256i d212 = _mm256_sub_epi16(vTwo212, _mm256_add_epi16(d210, d211));
			_mm256_storeu_si256((__m256i*)&sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW220 = _mm256_loadu_si256((const __m256i*)(row6_YZ + base_Y + snp_Z));
			__m256i d220 = _mm256_sub_epi16(vTW220, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_020[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_120[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_220[snp_Z], d220);

			__m256i vTW221 = _mm256_loadu_si256((const __m256i*)(row7_YZ + base_Y + snp_Z));
			__m256i d221 = _mm256_sub_epi16(vTW221, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_021[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_121[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_221[snp_Z], d221);

			__m256i d222 = _mm256_sub_epi16(vTwo222, _mm256_add_epi16(d220, d221));
			_mm256_storeu_si256((__m256i*)&sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		_mm256_storeu_si256((__m256i*)&sum_000[snp_Z], s000);
		_mm256_storeu_si256((__m256i*)&sum_001[snp_Z], s001);
		_mm256_storeu_si256((__m256i*)&sum_010[snp_Z], s010);
		_mm256_storeu_si256((__m256i*)&sum_011[snp_Z], s011);
		_mm256_storeu_si256((__m256i*)&sum_100[snp_Z], s100);
		_mm256_storeu_si256((__m256i*)&sum_101[snp_Z], s101);
		_mm256_storeu_si256((__m256i*)&sum_110[snp_Z], s110);
		_mm256_storeu_si256((__m256i*)&sum_111[snp_Z], s111);
	}
}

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
		int snp_Z_from_Y)
{
	int vl = get_num_vec_lanes();

	int numSnpBlocks = B_SIZE / vl;

	int snp_Y_divByVL = snp_Y / vl;   
	int snp_Y_remVL = snp_Y % vl;

	// Pack strides
	int pack_stride0 = countPacksGen0 * vl;
	int pack_stride1 = countPacksGen1 * vl;

	int dataX0_1_offset = numSnpBlocks * pack_stride0;
	int dataX1_1_offset = numSnpBlocks * pack_stride1;

	// Data pointers
	const uint16_t * __restrict dataX0_0_Y = snp_data_X0_Y + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX0_1_Y = snp_data_X0_Y + dataX0_1_offset + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_0_Y = snp_data_X1_Y + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_1_Y = snp_data_X1_Y + dataX1_1_offset + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;

	// Base pointers
	const uint16_t * __restrict dataX0_0_Z_base = snp_data_X0_Z;
	const uint16_t * __restrict dataX0_1_Z_base = snp_data_X0_Z + dataX0_1_offset;
	const uint16_t * __restrict dataX1_0_Z_base = snp_data_X1_Z;
	const uint16_t * __restrict dataX1_1_Z_base = snp_data_X1_Z + dataX1_1_offset;

	int table_size = B_SIZE * B_SIZE; 

	// XY
	const uint16_t * __restrict row0_XY = contTab2wayControls_XY;
	const uint16_t * __restrict row1_XY = row0_XY + table_size;
	const uint16_t * __restrict row2_XY = row1_XY + table_size;
	const uint16_t * __restrict row3_XY = row2_XY + table_size;
	const uint16_t * __restrict row4_XY = row3_XY + table_size;
	const uint16_t * __restrict row5_XY = row4_XY + table_size;
	const uint16_t * __restrict row6_XY = row5_XY + table_size;
	const uint16_t * __restrict row7_XY = row6_XY + table_size;
	const uint16_t * __restrict row8_XY = row7_XY + table_size;

	// XZ
	const uint16_t * __restrict row0_XZ = contTab2wayControls_XZ;
	const uint16_t * __restrict row1_XZ = row0_XZ + table_size;
	const uint16_t * __restrict row2_XZ = row1_XZ + table_size;
	const uint16_t * __restrict row3_XZ = row2_XZ + table_size;
	const uint16_t * __restrict row4_XZ = row3_XZ + table_size;
	const uint16_t * __restrict row5_XZ = row4_XZ + table_size;
	const uint16_t * __restrict row6_XZ = row5_XZ + table_size;
	const uint16_t * __restrict row7_XZ = row6_XZ + table_size;
	const uint16_t * __restrict row8_XZ = row7_XZ + table_size;

	// YZ
	const uint16_t * __restrict row0_YZ = contTab2wayControls_YZ;
	const uint16_t * __restrict row1_YZ = row0_YZ + table_size;
	const uint16_t * __restrict row2_YZ = row1_YZ + table_size;
	const uint16_t * __restrict row3_YZ = row2_YZ + table_size;
	const uint16_t * __restrict row4_YZ = row3_YZ + table_size;
	const uint16_t * __restrict row5_YZ = row4_YZ + table_size;
	const uint16_t * __restrict row6_YZ = row5_YZ + table_size;
	const uint16_t * __restrict row7_YZ = row6_YZ + table_size;
	const uint16_t * __restrict row8_YZ = row7_YZ + table_size;

	uint32_t base_X = snp_X * B_SIZE;
	uint32_t base_Y = snp_Y * B_SIZE;

	// Pre-loads invariant two-way values
	uint16_t twoWay_002 = row0_XY[base_X + snp_Y];
	uint16_t twoWay_012 = row1_XY[base_X + snp_Y];
	uint16_t twoWay_022 = row2_XY[base_X + snp_Y];
	uint16_t twoWay_102 = row3_XY[base_X + snp_Y];
	uint16_t twoWay_112 = row4_XY[base_X + snp_Y];
	uint16_t twoWay_122 = row5_XY[base_X + snp_Y];
	uint16_t twoWay_202 = row6_XY[base_X + snp_Y];
	uint16_t twoWay_212 = row7_XY[base_X + snp_Y];
	uint16_t twoWay_222 = row8_XY[base_X + snp_Y];

	int first_block = snp_Z_from_Y / vl;

	const __m256i vzero = _mm256_setzero_si256();

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		int snp_Z_divByVL = snp_Z / vl;
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 16 x 16-bit lanes
		__m256i s000 = vzero, s001 = vzero, s010 = vzero, s011 = vzero;
		__m256i s100 = vzero, s101 = vzero, s110 = vzero, s111 = vzero;

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes second genotype
		for (int block_i = 0; block_i < countPacksGen1; block_i++) {
			int sample_i = block_i * vl;

			uint16_t snp_Y0 = dataX1_0_Y[sample_i];
			uint16_t snp_Y1 = dataX1_1_Y[sample_i];
			__m256i vY0 = _mm256_set1_epi16(snp_Y0);
			__m256i vY1 = _mm256_set1_epi16(snp_Y1);

			__m256i vZ0 = _mm256_loadu_si256((const __m256i*)(dataX1_0_Z + sample_i));
			__m256i vZ1 = _mm256_loadu_si256((const __m256i*)(dataX1_1_Z + sample_i));

			__m256i and0 = _mm256_and_si256(vY0, vZ0);
			__m256i and1 = _mm256_and_si256(vY0, vZ1);
			__m256i and2 = _mm256_and_si256(vY1, vZ0);
			__m256i and3 = _mm256_and_si256(vY1, vZ1);

			__m256i pc0 = popcount16_avx2(and0);
			__m256i pc1 = popcount16_avx2(and1);
			__m256i pc2 = popcount16_avx2(and2);
			__m256i pc3 = popcount16_avx2(and3);

			s100 = _mm256_add_epi16(s100, pc0);
			s101 = _mm256_add_epi16(s101, pc1);
			s110 = _mm256_add_epi16(s110, pc2);
			s111 = _mm256_add_epi16(s111, pc3);
		}

		// Prepares two-way genotype counts as vectors
		__m256i vTwo002 = _mm256_set1_epi16(twoWay_002);
		__m256i vTwo012 = _mm256_set1_epi16(twoWay_012);
		__m256i vTwo102 = _mm256_set1_epi16(twoWay_102);
		__m256i vTwo112 = _mm256_set1_epi16(twoWay_112);
		__m256i vTwo022 = _mm256_set1_epi16(twoWay_022);
		__m256i vTwo122 = _mm256_set1_epi16(twoWay_122);
		__m256i vTwo202 = _mm256_set1_epi16(twoWay_202);
		__m256i vTwo212 = _mm256_set1_epi16(twoWay_212);
		__m256i vTwo222 = _mm256_set1_epi16(twoWay_222);

		// Inference of counts for genotypes having only the third SNP with the third genotype
		__m256i d002 = vzero;
		__m256i d012 = vzero;
		__m256i d102 = _mm256_sub_epi16(vTwo102, _mm256_add_epi16(s100, s101));
		__m256i d112 = _mm256_sub_epi16(vTwo112, _mm256_add_epi16(s110, s111));
		_mm256_storeu_si256((__m256i*)&sum_002[snp_Z], d002);
		_mm256_storeu_si256((__m256i*)&sum_012[snp_Z], d012);
		_mm256_storeu_si256((__m256i*)&sum_102[snp_Z], d102);
		_mm256_storeu_si256((__m256i*)&sum_112[snp_Z], d112);

		// Counts for genotypes {0,2,:} are known to be zero due to the first genotype of SNP X having a zero count
		__m256i d020 = vzero, d021 = vzero, d022 = vzero;
		{
			_mm256_storeu_si256((__m256i*)&sum_020[snp_Z], d020);

			_mm256_storeu_si256((__m256i*)&sum_021[snp_Z], d021);

			_mm256_storeu_si256((__m256i*)&sum_022[snp_Z], d022);
		}

		// Inference of counts for genotypes {1,2,:} using counts for second-order genotypes including SNPs X and Z  
		{
			__m256i vTW120 = _mm256_loadu_si256((const __m256i*)(row3_XZ + base_X + snp_Z));
			__m256i d120 = _mm256_sub_epi16(vTW120, _mm256_add_epi16(s100, s110));
			_mm256_storeu_si256((__m256i*)&sum_120[snp_Z], d120);

			__m256i vTW121 = _mm256_loadu_si256((const __m256i*)(row4_XZ + base_X + snp_Z));
			__m256i d121 = _mm256_sub_epi16(vTW121, _mm256_add_epi16(s101, s111));
			_mm256_storeu_si256((__m256i*)&sum_121[snp_Z], d121);

			__m256i d122 = _mm256_sub_epi16(vTwo122, _mm256_add_epi16(d120, d121));
			_mm256_storeu_si256((__m256i*)&sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW200 = _mm256_loadu_si256((const __m256i*)(row0_YZ + base_Y + snp_Z));
			__m256i d200 = _mm256_sub_epi16(vTW200, _mm256_add_epi16(s000, s100));
			_mm256_storeu_si256((__m256i*)&sum_200[snp_Z], d200);

			__m256i vTW201 = _mm256_loadu_si256((const __m256i*)(row1_YZ + base_Y + snp_Z));
			__m256i d201 = _mm256_sub_epi16(vTW201, _mm256_add_epi16(s001, s101));
			_mm256_storeu_si256((__m256i*)&sum_201[snp_Z], d201);

			__m256i d202 = _mm256_sub_epi16(vTwo202, _mm256_add_epi16(d200, d201));
			_mm256_storeu_si256((__m256i*)&sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW210 = _mm256_loadu_si256((const __m256i*)(row3_YZ + base_Y + snp_Z));
			__m256i d210 = _mm256_sub_epi16(vTW210, _mm256_add_epi16(s010, s110));
			_mm256_storeu_si256((__m256i*)&sum_210[snp_Z], d210);

			__m256i vTW211 = _mm256_loadu_si256((const __m256i*)(row4_YZ + base_Y + snp_Z));
			__m256i d211 = _mm256_sub_epi16(vTW211, _mm256_add_epi16(s011, s111));
			_mm256_storeu_si256((__m256i*)&sum_211[snp_Z], d211);

			__m256i d212 = _mm256_sub_epi16(vTwo212, _mm256_add_epi16(d210, d211));
			_mm256_storeu_si256((__m256i*)&sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW220 = _mm256_loadu_si256((const __m256i*)(row6_YZ + base_Y + snp_Z));
			__m256i d220 = _mm256_sub_epi16(vTW220, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_020[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_120[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_220[snp_Z], d220);

			__m256i vTW221 = _mm256_loadu_si256((const __m256i*)(row7_YZ + base_Y + snp_Z));
			__m256i d221 = _mm256_sub_epi16(vTW221, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_021[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_121[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_221[snp_Z], d221);

			__m256i d222 = _mm256_sub_epi16(vTwo222, _mm256_add_epi16(d220, d221));
			_mm256_storeu_si256((__m256i*)&sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		_mm256_storeu_si256((__m256i*)&sum_000[snp_Z], s000);
		_mm256_storeu_si256((__m256i*)&sum_001[snp_Z], s001);
		_mm256_storeu_si256((__m256i*)&sum_010[snp_Z], s010);
		_mm256_storeu_si256((__m256i*)&sum_011[snp_Z], s011);
		_mm256_storeu_si256((__m256i*)&sum_100[snp_Z], s100);
		_mm256_storeu_si256((__m256i*)&sum_101[snp_Z], s101);
		_mm256_storeu_si256((__m256i*)&sum_110[snp_Z], s110);
		_mm256_storeu_si256((__m256i*)&sum_111[snp_Z], s111);
	}
}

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
		int snp_Z_from_Y)
{
	int vl = get_num_vec_lanes();

	int numSnpBlocks = B_SIZE / vl;
	
	int snp_Y_divByVL = snp_Y / vl;
	int snp_Y_remVL = snp_Y % vl;

	// Pack strides
	int pack_stride0 = countPacksGen0 * vl;
	int pack_stride1 = countPacksGen1 * vl;

	int dataX0_1_offset = numSnpBlocks * pack_stride0;
	int dataX1_1_offset = numSnpBlocks * pack_stride1;

	// Data pointers
	const uint16_t * __restrict dataX0_0_Y = snp_data_X0_Y + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX0_1_Y = snp_data_X0_Y + dataX0_1_offset + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_0_Y = snp_data_X1_Y + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_1_Y = snp_data_X1_Y + dataX1_1_offset + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;

	// Base pointers 
	const uint16_t * __restrict dataX0_0_Z_base = snp_data_X0_Z;
	const uint16_t * __restrict dataX0_1_Z_base = snp_data_X0_Z + dataX0_1_offset;
	const uint16_t * __restrict dataX1_0_Z_base = snp_data_X1_Z;
	const uint16_t * __restrict dataX1_1_Z_base = snp_data_X1_Z + dataX1_1_offset;

	int table_size = B_SIZE * B_SIZE; 

	// XY
	const uint16_t * __restrict row0_XY = contTab2wayControls_XY;
	const uint16_t * __restrict row1_XY = row0_XY + table_size;
	const uint16_t * __restrict row2_XY = row1_XY + table_size;
	const uint16_t * __restrict row3_XY = row2_XY + table_size;
	const uint16_t * __restrict row4_XY = row3_XY + table_size;
	const uint16_t * __restrict row5_XY = row4_XY + table_size;
	const uint16_t * __restrict row6_XY = row5_XY + table_size;
	const uint16_t * __restrict row7_XY = row6_XY + table_size;
	const uint16_t * __restrict row8_XY = row7_XY + table_size;

	// XZ
	const uint16_t * __restrict row0_XZ = contTab2wayControls_XZ;
	const uint16_t * __restrict row1_XZ = row0_XZ + table_size;
	const uint16_t * __restrict row2_XZ = row1_XZ + table_size;
	const uint16_t * __restrict row3_XZ = row2_XZ + table_size;
	const uint16_t * __restrict row4_XZ = row3_XZ + table_size;
	const uint16_t * __restrict row5_XZ = row4_XZ + table_size;
	const uint16_t * __restrict row6_XZ = row5_XZ + table_size;
	const uint16_t * __restrict row7_XZ = row6_XZ + table_size;
	const uint16_t * __restrict row8_XZ = row7_XZ + table_size;

	// YZ
	const uint16_t * __restrict row0_YZ = contTab2wayControls_YZ;
	const uint16_t * __restrict row1_YZ = row0_YZ + table_size;
	const uint16_t * __restrict row2_YZ = row1_YZ + table_size;
	const uint16_t * __restrict row3_YZ = row2_YZ + table_size;
	const uint16_t * __restrict row4_YZ = row3_YZ + table_size;
	const uint16_t * __restrict row5_YZ = row4_YZ + table_size;
	const uint16_t * __restrict row6_YZ = row5_YZ + table_size;
	const uint16_t * __restrict row7_YZ = row6_YZ + table_size;
	const uint16_t * __restrict row8_YZ = row7_YZ + table_size;

	uint32_t base_X = snp_X * B_SIZE;
	uint32_t base_Y = snp_Y * B_SIZE;

	// Pre-loads invariant two-way values
	uint16_t twoWay_002 = row0_XY[base_X + snp_Y];
	uint16_t twoWay_012 = row1_XY[base_X + snp_Y];
	uint16_t twoWay_022 = row2_XY[base_X + snp_Y];
	uint16_t twoWay_102 = row3_XY[base_X + snp_Y];
	uint16_t twoWay_112 = row4_XY[base_X + snp_Y];
	uint16_t twoWay_122 = row5_XY[base_X + snp_Y];
	uint16_t twoWay_202 = row6_XY[base_X + snp_Y];
	uint16_t twoWay_212 = row7_XY[base_X + snp_Y];
	uint16_t twoWay_222 = row8_XY[base_X + snp_Y];

	int first_block = snp_Z_from_Y / vl;

	const __m256i vzero = _mm256_setzero_si256();

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		int snp_Z_divByVL = snp_Z / vl;
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 16 x 16-bit lanes
		__m256i s000 = vzero, s001 = vzero, s010 = vzero, s011 = vzero;
		__m256i s100 = vzero, s101 = vzero, s110 = vzero, s111 = vzero;

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes first genotype
		for (int block_i = 0; block_i < countPacksGen0; block_i++) {
			int sample_i = block_i * vl;

			uint16_t snp_Y0 = dataX0_0_Y[sample_i];
			uint16_t snp_Y1 = dataX0_1_Y[sample_i];
			__m256i vY0 = _mm256_set1_epi16(snp_Y0);
			__m256i vY1 = _mm256_set1_epi16(snp_Y1);

			__m256i vZ0 = _mm256_loadu_si256((const __m256i*)(dataX0_0_Z + sample_i));
			__m256i vZ1 = _mm256_loadu_si256((const __m256i*)(dataX0_1_Z + sample_i));

			__m256i and0 = _mm256_and_si256(vY0, vZ0);
			__m256i and1 = _mm256_and_si256(vY0, vZ1);
			__m256i and2 = _mm256_and_si256(vY1, vZ0);
			__m256i and3 = _mm256_and_si256(vY1, vZ1);

			__m256i pc0 = popcount16_avx2(and0);
			__m256i pc1 = popcount16_avx2(and1);
			__m256i pc2 = popcount16_avx2(and2);
			__m256i pc3 = popcount16_avx2(and3);

			s000 = _mm256_add_epi16(s000, pc0);
			s001 = _mm256_add_epi16(s001, pc1);
			s010 = _mm256_add_epi16(s010, pc2);
			s011 = _mm256_add_epi16(s011, pc3);
		}

		// Prepares two-way genotype counts as vectors
		__m256i vTwo002 = _mm256_set1_epi16(twoWay_002);
		__m256i vTwo012 = _mm256_set1_epi16(twoWay_012);
		__m256i vTwo102 = _mm256_set1_epi16(twoWay_102);
		__m256i vTwo112 = _mm256_set1_epi16(twoWay_112);
		__m256i vTwo022 = _mm256_set1_epi16(twoWay_022);
		__m256i vTwo122 = _mm256_set1_epi16(twoWay_122);
		__m256i vTwo202 = _mm256_set1_epi16(twoWay_202);
		__m256i vTwo212 = _mm256_set1_epi16(twoWay_212);
		__m256i vTwo222 = _mm256_set1_epi16(twoWay_222);

		// Inference of counts for genotypes having only the third SNP with the third genotype
		__m256i d002 = _mm256_sub_epi16(vTwo002, _mm256_add_epi16(s000, s001));
		__m256i d012 = _mm256_sub_epi16(vTwo012, _mm256_add_epi16(s010, s011));
		__m256i d102 = vzero;
		__m256i d112 = vzero;
		_mm256_storeu_si256((__m256i*)&sum_002[snp_Z], d002);
		_mm256_storeu_si256((__m256i*)&sum_012[snp_Z], d012);
		_mm256_storeu_si256((__m256i*)&sum_102[snp_Z], d102);
		_mm256_storeu_si256((__m256i*)&sum_112[snp_Z], d112);

		// Inference of counts for genotypes {0,2,:} using counts for second-order genotypes including SNPs X and Z
		{
			__m256i vTW020 = _mm256_loadu_si256((const __m256i*)(row0_XZ + base_X + snp_Z));
			__m256i d020 = _mm256_sub_epi16(vTW020, _mm256_add_epi16(s000, s010));
			_mm256_storeu_si256((__m256i*)&sum_020[snp_Z], d020);

			__m256i vTW021 = _mm256_loadu_si256((const __m256i*)(row1_XZ + base_X + snp_Z));
			__m256i d021 = _mm256_sub_epi16(vTW021, _mm256_add_epi16(s001, s011));
			_mm256_storeu_si256((__m256i*)&sum_021[snp_Z], d021);

			__m256i d022 = _mm256_sub_epi16(vTwo022, _mm256_add_epi16(d020, d021));
			_mm256_storeu_si256((__m256i*)&sum_022[snp_Z], d022);
		}

		// Counts for genotypes {1,2,:} are known to be zero due to the second genotype of SNP X having a zero count
		__m256i d120 = vzero, d121 = vzero, d122 = vzero;
		{
			_mm256_storeu_si256((__m256i*)&sum_120[snp_Z], d120);

			_mm256_storeu_si256((__m256i*)&sum_121[snp_Z], d121);

			_mm256_storeu_si256((__m256i*)&sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW200 = _mm256_loadu_si256((const __m256i*)(row0_YZ + base_Y + snp_Z));
			__m256i d200 = _mm256_sub_epi16(vTW200, _mm256_add_epi16(s000, s100));
			_mm256_storeu_si256((__m256i*)&sum_200[snp_Z], d200);

			__m256i vTW201 = _mm256_loadu_si256((const __m256i*)(row1_YZ + base_Y + snp_Z));
			__m256i d201 = _mm256_sub_epi16(vTW201, _mm256_add_epi16(s001, s101));
			_mm256_storeu_si256((__m256i*)&sum_201[snp_Z], d201);

			__m256i d202 = _mm256_sub_epi16(vTwo202, _mm256_add_epi16(d200, d201));
			_mm256_storeu_si256((__m256i*)&sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z
		{
			__m256i vTW210 = _mm256_loadu_si256((const __m256i*)(row3_YZ + base_Y + snp_Z));
			__m256i d210 = _mm256_sub_epi16(vTW210, _mm256_add_epi16(s010, s110));
			_mm256_storeu_si256((__m256i*)&sum_210[snp_Z], d210);

			__m256i vTW211 = _mm256_loadu_si256((const __m256i*)(row4_YZ + base_Y + snp_Z));
			__m256i d211 = _mm256_sub_epi16(vTW211, _mm256_add_epi16(s011, s111));
			_mm256_storeu_si256((__m256i*)&sum_211[snp_Z], d211);

			__m256i d212 = _mm256_sub_epi16(vTwo212, _mm256_add_epi16(d210, d211));
			_mm256_storeu_si256((__m256i*)&sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z
		{
			__m256i vTW220 = _mm256_loadu_si256((const __m256i*)(row6_YZ + base_Y + snp_Z));
			__m256i d220 = _mm256_sub_epi16(vTW220, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_020[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_120[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_220[snp_Z], d220);

			__m256i vTW221 = _mm256_loadu_si256((const __m256i*)(row7_YZ + base_Y + snp_Z));
			__m256i d221 = _mm256_sub_epi16(vTW221, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_021[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_121[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_221[snp_Z], d221);

			__m256i d222 = _mm256_sub_epi16(vTwo222, _mm256_add_epi16(d220, d221));
			_mm256_storeu_si256((__m256i*)&sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		_mm256_storeu_si256((__m256i*)&sum_000[snp_Z], s000);
		_mm256_storeu_si256((__m256i*)&sum_001[snp_Z], s001);
		_mm256_storeu_si256((__m256i*)&sum_010[snp_Z], s010);
		_mm256_storeu_si256((__m256i*)&sum_011[snp_Z], s011);
		_mm256_storeu_si256((__m256i*)&sum_100[snp_Z], s100);
		_mm256_storeu_si256((__m256i*)&sum_101[snp_Z], s101);
		_mm256_storeu_si256((__m256i*)&sum_110[snp_Z], s110);
		_mm256_storeu_si256((__m256i*)&sum_111[snp_Z], s111);
	}
}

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
		int snp_Z_from_Y)
{
	int vl = get_num_vec_lanes();

	int numSnpBlocks = B_SIZE / vl;

	int snp_Y_divByVL = snp_Y / vl;   
	int snp_Y_remVL = snp_Y % vl;

	// Pack strides
	int pack_stride0 = countPacksGen0 * vl;
	int pack_stride1 = countPacksGen1 * vl;

	int dataX0_1_offset = numSnpBlocks * pack_stride0;
	int dataX1_1_offset = numSnpBlocks * pack_stride1;

	// Data pointers
	const uint16_t * __restrict dataX0_0_Y = snp_data_X0_Y + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX0_1_Y = snp_data_X0_Y + dataX0_1_offset + snp_Y_divByVL * pack_stride0 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_0_Y = snp_data_X1_Y + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;
	const uint16_t * __restrict dataX1_1_Y = snp_data_X1_Y + dataX1_1_offset + snp_Y_divByVL * pack_stride1 + snp_Y_remVL;

	// Base pointers 
	const uint16_t * __restrict dataX0_0_Z_base = snp_data_X0_Z;
	const uint16_t * __restrict dataX0_1_Z_base = snp_data_X0_Z + dataX0_1_offset;
	const uint16_t * __restrict dataX1_0_Z_base = snp_data_X1_Z;
	const uint16_t * __restrict dataX1_1_Z_base = snp_data_X1_Z + dataX1_1_offset;

	int table_size = B_SIZE * B_SIZE; 

	// XY
	const uint16_t * __restrict row0_XY = contTab2wayControls_XY;
	const uint16_t * __restrict row1_XY = row0_XY + table_size;
	const uint16_t * __restrict row2_XY = row1_XY + table_size;
	const uint16_t * __restrict row3_XY = row2_XY + table_size;
	const uint16_t * __restrict row4_XY = row3_XY + table_size;
	const uint16_t * __restrict row5_XY = row4_XY + table_size;
	const uint16_t * __restrict row6_XY = row5_XY + table_size;
	const uint16_t * __restrict row7_XY = row6_XY + table_size;
	const uint16_t * __restrict row8_XY = row7_XY + table_size;

	// XZ
	const uint16_t * __restrict row0_XZ = contTab2wayControls_XZ;
	const uint16_t * __restrict row1_XZ = row0_XZ + table_size;
	const uint16_t * __restrict row2_XZ = row1_XZ + table_size;
	const uint16_t * __restrict row3_XZ = row2_XZ + table_size;
	const uint16_t * __restrict row4_XZ = row3_XZ + table_size;
	const uint16_t * __restrict row5_XZ = row4_XZ + table_size;
	const uint16_t * __restrict row6_XZ = row5_XZ + table_size;
	const uint16_t * __restrict row7_XZ = row6_XZ + table_size;
	const uint16_t * __restrict row8_XZ = row7_XZ + table_size;

	// YZ
	const uint16_t * __restrict row0_YZ = contTab2wayControls_YZ;
	const uint16_t * __restrict row1_YZ = row0_YZ + table_size;
	const uint16_t * __restrict row2_YZ = row1_YZ + table_size;
	const uint16_t * __restrict row3_YZ = row2_YZ + table_size;
	const uint16_t * __restrict row4_YZ = row3_YZ + table_size;
	const uint16_t * __restrict row5_YZ = row4_YZ + table_size;
	const uint16_t * __restrict row6_YZ = row5_YZ + table_size;
	const uint16_t * __restrict row7_YZ = row6_YZ + table_size;
	const uint16_t * __restrict row8_YZ = row7_YZ + table_size;

	uint32_t base_X = snp_X * B_SIZE;
	uint32_t base_Y = snp_Y * B_SIZE;

	// Pre-loads invariant two-way values
	uint16_t twoWay_002 = row0_XY[base_X + snp_Y];
	uint16_t twoWay_012 = row1_XY[base_X + snp_Y];
	uint16_t twoWay_022 = row2_XY[base_X + snp_Y];
	uint16_t twoWay_102 = row3_XY[base_X + snp_Y];
	uint16_t twoWay_112 = row4_XY[base_X + snp_Y];
	uint16_t twoWay_122 = row5_XY[base_X + snp_Y];
	uint16_t twoWay_202 = row6_XY[base_X + snp_Y];
	uint16_t twoWay_212 = row7_XY[base_X + snp_Y];
	uint16_t twoWay_222 = row8_XY[base_X + snp_Y];

	int first_block = snp_Z_from_Y / vl;

	const __m256i vzero = _mm256_setzero_si256();

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		int snp_Z_divByVL = snp_Z / vl;
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 16 x 16-bit lanes
		__m256i s000 = vzero, s001 = vzero, s010 = vzero, s011 = vzero;
		__m256i s100 = vzero, s101 = vzero, s110 = vzero, s111 = vzero;

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Prepares two-way genotype counts as vectors
		__m256i vTwo002 = _mm256_set1_epi16(twoWay_002);
		__m256i vTwo012 = _mm256_set1_epi16(twoWay_012);
		__m256i vTwo102 = _mm256_set1_epi16(twoWay_102);
		__m256i vTwo112 = _mm256_set1_epi16(twoWay_112);
		__m256i vTwo022 = _mm256_set1_epi16(twoWay_022);
		__m256i vTwo122 = _mm256_set1_epi16(twoWay_122);
		__m256i vTwo202 = _mm256_set1_epi16(twoWay_202);
		__m256i vTwo212 = _mm256_set1_epi16(twoWay_212);
		__m256i vTwo222 = _mm256_set1_epi16(twoWay_222);

		// Inference of counts for genotypes having only the third SNP with the third genotype
		__m256i d002 = vzero;
		__m256i d012 = vzero;
		__m256i d102 = vzero;
		__m256i d112 = vzero;
		_mm256_storeu_si256((__m256i*)&sum_002[snp_Z], d002);
		_mm256_storeu_si256((__m256i*)&sum_012[snp_Z], d012);
		_mm256_storeu_si256((__m256i*)&sum_102[snp_Z], d102);
		_mm256_storeu_si256((__m256i*)&sum_112[snp_Z], d112);

		// Counts for genotypes {0,2,:} are known to be zero due to the first genotype of SNP X having a zero count
		__m256i d020 = vzero, d021 = vzero, d022 = vzero;
		{
			_mm256_storeu_si256((__m256i*)&sum_020[snp_Z], d020);

			_mm256_storeu_si256((__m256i*)&sum_021[snp_Z], d021);

			_mm256_storeu_si256((__m256i*)&sum_022[snp_Z], d022);
		}

		// Counts for genotypes {1,2,:} are known to be zero due to the second genotype of SNP X having a zero count
		__m256i d120 = vzero, d121 = vzero, d122 = vzero;
		{
			_mm256_storeu_si256((__m256i*)&sum_120[snp_Z], d120);

			_mm256_storeu_si256((__m256i*)&sum_121[snp_Z], d121);

			_mm256_storeu_si256((__m256i*)&sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW200 = _mm256_loadu_si256((const __m256i*)(row0_YZ + base_Y + snp_Z));
			__m256i d200 = _mm256_sub_epi16(vTW200, _mm256_add_epi16(s000, s100));
			_mm256_storeu_si256((__m256i*)&sum_200[snp_Z], d200);

			__m256i vTW201 = _mm256_loadu_si256((const __m256i*)(row1_YZ + base_Y + snp_Z));
			__m256i d201 = _mm256_sub_epi16(vTW201, _mm256_add_epi16(s001, s101));
			_mm256_storeu_si256((__m256i*)&sum_201[snp_Z], d201);

			__m256i d202 = _mm256_sub_epi16(vTwo202, _mm256_add_epi16(d200, d201));
			_mm256_storeu_si256((__m256i*)&sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW210 = _mm256_loadu_si256((const __m256i*)(row3_YZ + base_Y + snp_Z));
			__m256i d210 = _mm256_sub_epi16(vTW210, _mm256_add_epi16(s010, s110));
			_mm256_storeu_si256((__m256i*)&sum_210[snp_Z], d210);

			__m256i vTW211 = _mm256_loadu_si256((const __m256i*)(row4_YZ + base_Y + snp_Z));
			__m256i d211 = _mm256_sub_epi16(vTW211, _mm256_add_epi16(s011, s111));
			_mm256_storeu_si256((__m256i*)&sum_211[snp_Z], d211);

			__m256i d212 = _mm256_sub_epi16(vTwo212, _mm256_add_epi16(d210, d211));
			_mm256_storeu_si256((__m256i*)&sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z  
		{
			__m256i vTW220 = _mm256_loadu_si256((const __m256i*)(row6_YZ + base_Y + snp_Z));
			__m256i d220 = _mm256_sub_epi16(vTW220, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_020[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_120[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_220[snp_Z], d220);

			__m256i vTW221 = _mm256_loadu_si256((const __m256i*)(row7_YZ + base_Y + snp_Z));
			__m256i d221 = _mm256_sub_epi16(vTW221, _mm256_add_epi16(
						_mm256_loadu_si256((const __m256i*)&sum_021[snp_Z]),
						_mm256_loadu_si256((const __m256i*)&sum_121[snp_Z])
						));
			_mm256_storeu_si256((__m256i*)&sum_221[snp_Z], d221);

			__m256i d222 = _mm256_sub_epi16(vTwo222, _mm256_add_epi16(d220, d221));
			_mm256_storeu_si256((__m256i*)&sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		_mm256_storeu_si256((__m256i*)&sum_000[snp_Z], s000);
		_mm256_storeu_si256((__m256i*)&sum_001[snp_Z], s001);
		_mm256_storeu_si256((__m256i*)&sum_010[snp_Z], s010);
		_mm256_storeu_si256((__m256i*)&sum_011[snp_Z], s011);
		_mm256_storeu_si256((__m256i*)&sum_100[snp_Z], s100);
		_mm256_storeu_si256((__m256i*)&sum_101[snp_Z], s101);
		_mm256_storeu_si256((__m256i*)&sum_110[snp_Z], s110);
		_mm256_storeu_si256((__m256i*)&sum_111[snp_Z], s111);
	}
}

