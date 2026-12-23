#include "vector.hpp"

#include <arm_sve.h>

/* Number of 16-bit lanes per SVE vector */
int get_num_vec_lanes() {
	return svcnth();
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
	snp_data_X0_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Y, 256);
	snp_data_X1_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Y, 256);
	snp_data_X0_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Z, 256);
	snp_data_X1_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Z, 256);

	contTab2wayControls_XY = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XY, 256);
	contTab2wayControls_XZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XZ, 256);
	contTab2wayControls_YZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_YZ, 256);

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

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		svbool_t pred = svptrue_b16();	
		int snp_Z_divByVL = snp_Z / vl;	
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 32 x 16-bit lanes
		svuint16_t s000 = svdup_u16(0), s001 = svdup_u16(0),
			   s010 = svdup_u16(0), s011 = svdup_u16(0);
		svuint16_t s100 = svdup_u16(0), s101 = svdup_u16(0),
			   s110 = svdup_u16(0), s111 = svdup_u16(0);

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes first genotype
		for (int block_i = 0; block_i < countPacksGen0; block_i++) {

			int sample_i = block_i * vl;
			uint16_t snp_Y0 = dataX0_0_Y[sample_i];
			uint16_t snp_Y1 = dataX0_1_Y[sample_i];
			svuint16_t vY0 = svdup_u16(snp_Y0);
			svuint16_t vY1 = svdup_u16(snp_Y1);
			svuint16_t vZ0 = svld1(pred, dataX0_0_Z + sample_i);
			svuint16_t vZ1 = svld1(pred, dataX0_1_Z + sample_i);

			s000 = svadd_u16_x(pred, s000, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ0)));
			s001 = svadd_u16_x(pred, s001, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ1)));
			s010 = svadd_u16_x(pred, s010, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ0)));
			s011 = svadd_u16_x(pred, s011, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ1)));
		}

		// Processes second genotype
		for (int block_i = 0; block_i < countPacksGen1; block_i++) {

			int sample_i = block_i * vl;
			uint16_t snp_Y0 = dataX1_0_Y[sample_i];
			uint16_t snp_Y1 = dataX1_1_Y[sample_i];
			svuint16_t vY0 = svdup_u16(snp_Y0);
			svuint16_t vY1 = svdup_u16(snp_Y1);
			svuint16_t vZ0 = svld1(pred, dataX1_0_Z + sample_i);
			svuint16_t vZ1 = svld1(pred, dataX1_1_Z + sample_i);

			s100 = svadd_u16_x(pred, s100, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ0)));
			s101 = svadd_u16_x(pred, s101, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ1)));
			s110 = svadd_u16_x(pred, s110, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ0)));
			s111 = svadd_u16_x(pred, s111, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ1)));
		}

		// Inference of counts for genotypes having only the third SNP with the third genotype
		svuint16_t d002 = svsub_u16_x(pred, svdup_u16(twoWay_002), svadd_u16_x(pred, s000, s001));
		svuint16_t d012 = svsub_u16_x(pred, svdup_u16(twoWay_012), svadd_u16_x(pred, s010, s011));
		svuint16_t d102 = svsub_u16_x(pred, svdup_u16(twoWay_102), svadd_u16_x(pred, s100, s101));
		svuint16_t d112 = svsub_u16_x(pred, svdup_u16(twoWay_112), svadd_u16_x(pred, s110, s111));
		svst1(pred, &sum_002[snp_Z], d002);
		svst1(pred, &sum_012[snp_Z], d012);
		svst1(pred, &sum_102[snp_Z], d102);
		svst1(pred, &sum_112[snp_Z], d112);

		// Inference of counts for genotypes {0,2,:} using counts for second-order genotypes including SNPs X and Z  
		svuint16_t d020, d021, d022;	
		{
			svuint16_t vTW020 = svld1(pred, row0_XZ + base_X + snp_Z);
			d020 = svsub_u16_x(pred, vTW020, svadd_u16_x(pred, s000, s010));
			svst1(pred, &sum_020[snp_Z], d020);

			svuint16_t vTW021 = svld1(pred, row1_XZ + base_X + snp_Z);
			d021 = svsub_u16_x(pred, vTW021, svadd_u16_x(pred, s001, s011));
			svst1(pred, &sum_021[snp_Z], d021);

			d022 = svsub_u16_x(pred, svdup_u16(twoWay_022), svadd_u16_x(pred, d020, d021));
			svst1(pred, &sum_022[snp_Z], d022);
		}

		// Inference of counts for genotypes {1,2,:} using counts for second-order genotypes including SNPs X and Z  
		svuint16_t d120, d121, d122;
		{
			svuint16_t vTW120 = svld1(pred, row3_XZ + base_X + snp_Z);
			d120 = svsub_u16_x(pred, vTW120, svadd_u16_x(pred, s100, s110));
			svst1(pred, &sum_120[snp_Z], d120);

			svuint16_t vTW121 = svld1(pred, row4_XZ + base_X + snp_Z);
			d121 = svsub_u16_x(pred, vTW121, svadd_u16_x(pred, s101, s111));
			svst1(pred, &sum_121[snp_Z], d121);

			d122 = svsub_u16_x(pred, svdup_u16(twoWay_122), svadd_u16_x(pred, d120, d121));
			svst1(pred, &sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z  
		svuint16_t d200, d201, d202;
		{
			svuint16_t vTW200 = svld1(pred, row0_YZ + base_Y + snp_Z);
			d200 = svsub_u16_x(pred, vTW200, svadd_u16_x(pred, s000, s100));
			svst1(pred, &sum_200[snp_Z], d200);

			svuint16_t vTW201 = svld1(pred, row1_YZ + base_Y + snp_Z);
			d201 = svsub_u16_x(pred, vTW201, svadd_u16_x(pred, s001, s101));
			svst1(pred, &sum_201[snp_Z], d201);

			svuint16_t d202 = svsub_u16_x(pred, svdup_u16(twoWay_202), svadd_u16_x(pred, d200, d201));
			svst1(pred, &sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z  
		svuint16_t d210, d211, d212;	
		{
			svuint16_t vTW210 = svld1(pred, row3_YZ + base_Y + snp_Z);
			d210 = svsub_u16_x(pred, vTW210, svadd_u16_x(pred, s010, s110));
			svst1(pred, &sum_210[snp_Z], d210);

			svuint16_t vTW211 = svld1(pred, row4_YZ + base_Y + snp_Z);
			d211 = svsub_u16_x(pred, vTW211, svadd_u16_x(pred, s011, s111));
			svst1(pred, &sum_211[snp_Z], d211);

			d212 = svsub_u16_x(pred, svdup_u16(twoWay_212), svadd_u16_x(pred, d210, d211));
			svst1(pred, &sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z  
		svuint16_t d220, d221, d222;
		{
			svuint16_t vTW220 = svld1(pred, row6_YZ + base_Y + snp_Z);
			d220 = svsub_u16_x(pred, vTW220, svadd_u16_x(pred, d020, d120));
			svst1(pred, &sum_220[snp_Z], d220);

			svuint16_t vTW221 = svld1(pred, row7_YZ + base_Y + snp_Z);
			d221 = svsub_u16_x(pred, vTW221, svadd_u16_x(pred, d021, d121));
			svst1(pred, &sum_221[snp_Z], d221);

			d222 = svsub_u16_x(pred, svdup_u16(twoWay_222), svadd_u16_x(pred, d220, d221));
			svst1(pred, &sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		svst1(pred, &sum_000[snp_Z], s000);
		svst1(pred, &sum_001[snp_Z], s001);
		svst1(pred, &sum_010[snp_Z], s010);
		svst1(pred, &sum_011[snp_Z], s011);
		svst1(pred, &sum_100[snp_Z], s100);
		svst1(pred, &sum_101[snp_Z], s101);
		svst1(pred, &sum_110[snp_Z], s110);
		svst1(pred, &sum_111[snp_Z], s111);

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

	snp_data_X0_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Y, 256);
	snp_data_X1_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Y, 256);
	snp_data_X0_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Z, 256);
	snp_data_X1_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Z, 256);

	contTab2wayControls_XY = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XY, 256);
	contTab2wayControls_XZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XZ, 256);
	contTab2wayControls_YZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_YZ, 256);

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

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		svbool_t pred = svptrue_b16();	
		int snp_Z_divByVL = snp_Z / vl;	
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 32 x 16-bit lanes
		svuint16_t s000 = svdup_u16(0), s001 = svdup_u16(0),
			   s010 = svdup_u16(0), s011 = svdup_u16(0);
		svuint16_t s100 = svdup_u16(0), s101 = svdup_u16(0),
			   s110 = svdup_u16(0), s111 = svdup_u16(0);

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes second genotype
		for (int block_i = 0; block_i < countPacksGen1; block_i++) {
			int sample_i = block_i * vl;
			uint16_t snp_Y0 = dataX1_0_Y[sample_i];
			uint16_t snp_Y1 = dataX1_1_Y[sample_i];
			svuint16_t vY0 = svdup_u16(snp_Y0);
			svuint16_t vY1 = svdup_u16(snp_Y1);
			svuint16_t vZ0 = svld1(pred, dataX1_0_Z + sample_i);
			svuint16_t vZ1 = svld1(pred, dataX1_1_Z + sample_i);

			s100 = svadd_u16_x(pred, s100, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ0)));
			s101 = svadd_u16_x(pred, s101, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ1)));
			s110 = svadd_u16_x(pred, s110, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ0)));
			s111 = svadd_u16_x(pred, s111, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ1)));
		}

		// Inference of counts for genotypes having only the third SNP with the third genotype
		svuint16_t d002 = svdup_u16(0);
		svuint16_t d012 = svdup_u16(0);
		svuint16_t d102 = svsub_u16_x(pred, svdup_u16(twoWay_102), svadd_u16_x(pred, s100, s101));
		svuint16_t d112 = svsub_u16_x(pred, svdup_u16(twoWay_112), svadd_u16_x(pred, s110, s111));
		svst1(pred, &sum_002[snp_Z], d002);
		svst1(pred, &sum_012[snp_Z], d012);
		svst1(pred, &sum_102[snp_Z], d102);
		svst1(pred, &sum_112[snp_Z], d112);

		// Counts for genotypes {0,2,:} are known to be zero due to the first genotype of SNP X having a zero count
		svuint16_t d020 = svdup_u16(0), d021 = svdup_u16(0), d022 = svdup_u16(0);	
		{
			svst1(pred, &sum_020[snp_Z], d020);

			svst1(pred, &sum_021[snp_Z], d021);

			svst1(pred, &sum_022[snp_Z], d022);
		}

		// Inference of counts for genotypes {1,2,:} using counts for second-order genotypes including SNPs X and Z
		svuint16_t d120, d121, d122;
		{
			svuint16_t vTW120 = svld1(pred, row3_XZ + base_X + snp_Z);
			d120 = svsub_u16_x(pred, vTW120, svadd_u16_x(pred, s100, s110));
			svst1(pred, &sum_120[snp_Z], d120);

			svuint16_t vTW121 = svld1(pred, row4_XZ + base_X + snp_Z);
			d121 = svsub_u16_x(pred, vTW121, svadd_u16_x(pred, s101, s111));
			svst1(pred, &sum_121[snp_Z], d121);

			d122 = svsub_u16_x(pred, svdup_u16(twoWay_122), svadd_u16_x(pred, d120, d121));
			svst1(pred, &sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d200, d201, d202;
		{
			svuint16_t vTW200 = svld1(pred, row0_YZ + base_Y + snp_Z);
			d200 = svsub_u16_x(pred, vTW200, svadd_u16_x(pred, s000, s100));
			svst1(pred, &sum_200[snp_Z], d200);

			svuint16_t vTW201 = svld1(pred, row1_YZ + base_Y + snp_Z);
			d201 = svsub_u16_x(pred, vTW201, svadd_u16_x(pred, s001, s101));
			svst1(pred, &sum_201[snp_Z], d201);

			svuint16_t d202 = svsub_u16_x(pred, svdup_u16(twoWay_202), svadd_u16_x(pred, d200, d201));
			svst1(pred, &sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d210, d211, d212;	
		{
			svuint16_t vTW210 = svld1(pred, row3_YZ + base_Y + snp_Z);
			d210 = svsub_u16_x(pred, vTW210, svadd_u16_x(pred, s010, s110));
			svst1(pred, &sum_210[snp_Z], d210);

			svuint16_t vTW211 = svld1(pred, row4_YZ + base_Y + snp_Z);
			d211 = svsub_u16_x(pred, vTW211, svadd_u16_x(pred, s011, s111));
			svst1(pred, &sum_211[snp_Z], d211);

			d212 = svsub_u16_x(pred, svdup_u16(twoWay_212), svadd_u16_x(pred, d210, d211));
			svst1(pred, &sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d220, d221, d222;
		{
			svuint16_t vTW220 = svld1(pred, row6_YZ + base_Y + snp_Z);
			d220 = svsub_u16_x(pred, vTW220, svadd_u16_x(pred, d020, d120));
			svst1(pred, &sum_220[snp_Z], d220);

			svuint16_t vTW221 = svld1(pred, row7_YZ + base_Y + snp_Z);
			d221 = svsub_u16_x(pred, vTW221, svadd_u16_x(pred, d021, d121));
			svst1(pred, &sum_221[snp_Z], d221);

			d222 = svsub_u16_x(pred, svdup_u16(twoWay_222), svadd_u16_x(pred, d220, d221));
			svst1(pred, &sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		svst1(pred, &sum_000[snp_Z], s000);
		svst1(pred, &sum_001[snp_Z], s001);
		svst1(pred, &sum_010[snp_Z], s010);
		svst1(pred, &sum_011[snp_Z], s011);
		svst1(pred, &sum_100[snp_Z], s100);
		svst1(pred, &sum_101[snp_Z], s101);
		svst1(pred, &sum_110[snp_Z], s110);
		svst1(pred, &sum_111[snp_Z], s111);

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

	snp_data_X0_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Y, 256);
	snp_data_X1_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Y, 256);
	snp_data_X0_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Z, 256);
	snp_data_X1_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Z, 256);

	contTab2wayControls_XY = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XY, 256);
	contTab2wayControls_XZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XZ, 256);
	contTab2wayControls_YZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_YZ, 256);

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

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		svbool_t pred = svptrue_b16();	
		int snp_Z_divByVL = snp_Z / vl;	
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 32 x 16-bit lanes
		svuint16_t s000 = svdup_u16(0), s001 = svdup_u16(0),
			   s010 = svdup_u16(0), s011 = svdup_u16(0);
		svuint16_t s100 = svdup_u16(0), s101 = svdup_u16(0),
			   s110 = svdup_u16(0), s111 = svdup_u16(0);

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Processes first genotype
		for (int block_i = 0; block_i < countPacksGen0; block_i++) {

			int sample_i = block_i * vl;
			uint16_t snp_Y0 = dataX0_0_Y[sample_i];
			uint16_t snp_Y1 = dataX0_1_Y[sample_i];
			svuint16_t vY0 = svdup_u16(snp_Y0);
			svuint16_t vY1 = svdup_u16(snp_Y1);
			svuint16_t vZ0 = svld1(pred, dataX0_0_Z + sample_i);
			svuint16_t vZ1 = svld1(pred, dataX0_1_Z + sample_i);

			s000 = svadd_u16_x(pred, s000, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ0)));
			s001 = svadd_u16_x(pred, s001, svcnt_u16_x(pred, svand_u16_x(pred, vY0, vZ1)));
			s010 = svadd_u16_x(pred, s010, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ0)));
			s011 = svadd_u16_x(pred, s011, svcnt_u16_x(pred, svand_u16_x(pred, vY1, vZ1)));
		}

		// Inference of counts for genotypes having only the third SNP with the third genotype
		svuint16_t d002 = svsub_u16_x(pred, svdup_u16(twoWay_002), svadd_u16_x(pred, s000, s001));
		svuint16_t d012 = svsub_u16_x(pred, svdup_u16(twoWay_012), svadd_u16_x(pred, s010, s011));
		svuint16_t d102 = svdup_u16(0);
		svuint16_t d112 = svdup_u16(0);
		svst1(pred, &sum_002[snp_Z], d002);
		svst1(pred, &sum_012[snp_Z], d012);
		svst1(pred, &sum_102[snp_Z], d102);
		svst1(pred, &sum_112[snp_Z], d112);

		// Inference of counts for genotypes {0,2,:} using counts for second-order genotypes including SNPs X and Z
		svuint16_t d020, d021, d022;	
		{
			svuint16_t vTW020 = svld1(pred, row0_XZ + base_X + snp_Z);
			d020 = svsub_u16_x(pred, vTW020, svadd_u16_x(pred, s000, s010));
			svst1(pred, &sum_020[snp_Z], d020);

			svuint16_t vTW021 = svld1(pred, row1_XZ + base_X + snp_Z);
			d021 = svsub_u16_x(pred, vTW021, svadd_u16_x(pred, s001, s011));
			svst1(pred, &sum_021[snp_Z], d021);

			d022 = svsub_u16_x(pred, svdup_u16(twoWay_022), svadd_u16_x(pred, d020, d021));
			svst1(pred, &sum_022[snp_Z], d022);
		}

		// Counts for genotypes {1,2,:} are known to be zero due to the second genotype of SNP X having a zero count
		svuint16_t d120 = svdup_u16(0), d121 = svdup_u16(0), d122 = svdup_u16(0);
		{
			svst1(pred, &sum_120[snp_Z], d120);

			svst1(pred, &sum_121[snp_Z], d121);

			svst1(pred, &sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d200, d201, d202;
		{
			svuint16_t vTW200 = svld1(pred, row0_YZ + base_Y + snp_Z);
			d200 = svsub_u16_x(pred, vTW200, svadd_u16_x(pred, s000, s100));
			svst1(pred, &sum_200[snp_Z], d200);

			svuint16_t vTW201 = svld1(pred, row1_YZ + base_Y + snp_Z);
			d201 = svsub_u16_x(pred, vTW201, svadd_u16_x(pred, s001, s101));
			svst1(pred, &sum_201[snp_Z], d201);

			svuint16_t d202 = svsub_u16_x(pred, svdup_u16(twoWay_202), svadd_u16_x(pred, d200, d201));
			svst1(pred, &sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d210, d211, d212;	
		{
			svuint16_t vTW210 = svld1(pred, row3_YZ + base_Y + snp_Z);
			d210 = svsub_u16_x(pred, vTW210, svadd_u16_x(pred, s010, s110));
			svst1(pred, &sum_210[snp_Z], d210);

			svuint16_t vTW211 = svld1(pred, row4_YZ + base_Y + snp_Z);
			d211 = svsub_u16_x(pred, vTW211, svadd_u16_x(pred, s011, s111));
			svst1(pred, &sum_211[snp_Z], d211);

			d212 = svsub_u16_x(pred, svdup_u16(twoWay_212), svadd_u16_x(pred, d210, d211));
			svst1(pred, &sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d220, d221, d222;
		{
			svuint16_t vTW220 = svld1(pred, row6_YZ + base_Y + snp_Z);
			d220 = svsub_u16_x(pred, vTW220, svadd_u16_x(pred, d020, d120));
			svst1(pred, &sum_220[snp_Z], d220);

			svuint16_t vTW221 = svld1(pred, row7_YZ + base_Y + snp_Z);
			d221 = svsub_u16_x(pred, vTW221, svadd_u16_x(pred, d021, d121));
			svst1(pred, &sum_221[snp_Z], d221);

			d222 = svsub_u16_x(pred, svdup_u16(twoWay_222), svadd_u16_x(pred, d220, d221));
			svst1(pred, &sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		svst1(pred, &sum_000[snp_Z], s000);
		svst1(pred, &sum_001[snp_Z], s001);
		svst1(pred, &sum_010[snp_Z], s010);
		svst1(pred, &sum_011[snp_Z], s011);
		svst1(pred, &sum_100[snp_Z], s100);
		svst1(pred, &sum_101[snp_Z], s101);
		svst1(pred, &sum_110[snp_Z], s110);
		svst1(pred, &sum_111[snp_Z], s111);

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

	snp_data_X0_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Y, 256);
	snp_data_X1_Y = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Y, 256);
	snp_data_X0_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X0_Z, 256);
	snp_data_X1_Z = (const uint16_t *) __builtin_assume_aligned(snp_data_X1_Z, 256);

	contTab2wayControls_XY = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XY, 256);
	contTab2wayControls_XZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_XZ, 256);
	contTab2wayControls_YZ = (const uint16_t *) __builtin_assume_aligned(contTab2wayControls_YZ, 256);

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

	// Main loop processing SNP blocks
	for (int snp_block = first_block; snp_block < numSnpBlocks; snp_block++) {
		int snp_Z = snp_block * vl;
		svbool_t pred = svptrue_b16();	
		int snp_Z_divByVL = snp_Z / vl;	
		int snp_Z_indexCalc_X0 = snp_Z_divByVL * pack_stride0;
		int snp_Z_indexCalc_X1 = snp_Z_divByVL * pack_stride1;

		// Accumulators implemented with 32 x 16-bit lanes
		svuint16_t s000 = svdup_u16(0), s001 = svdup_u16(0),
			   s010 = svdup_u16(0), s011 = svdup_u16(0);
		svuint16_t s100 = svdup_u16(0), s101 = svdup_u16(0),
			   s110 = svdup_u16(0), s111 = svdup_u16(0);

		const uint16_t * __restrict dataX0_0_Z = dataX0_0_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX0_1_Z = dataX0_1_Z_base + snp_Z_indexCalc_X0;
		const uint16_t * __restrict dataX1_0_Z = dataX1_0_Z_base + snp_Z_indexCalc_X1;
		const uint16_t * __restrict dataX1_1_Z = dataX1_1_Z_base + snp_Z_indexCalc_X1;

		// Inference of counts for genotypes having only the third SNP with the third genotype
		svuint16_t d002 = svdup_u16(0);
		svuint16_t d012 = svdup_u16(0);
		svuint16_t d102 = svdup_u16(0);
		svuint16_t d112 = svdup_u16(0);
		svst1(pred, &sum_002[snp_Z], d002);
		svst1(pred, &sum_012[snp_Z], d012);
		svst1(pred, &sum_102[snp_Z], d102);
		svst1(pred, &sum_112[snp_Z], d112);

		// Counts for genotypes {0,2,:} are known to be zero due to the first genotype of SNP X having a zero count
		svuint16_t d020 = svdup_u16(0), d021 = svdup_u16(0), d022 = svdup_u16(0);
		{
			svst1(pred, &sum_020[snp_Z], d020);

			svst1(pred, &sum_021[snp_Z], d021);

			svst1(pred, &sum_022[snp_Z], d022);
		}

		// Counts for genotypes {1,2,:} are known to be zero due to the second genotype of SNP X having a zero count
		svuint16_t d120 = svdup_u16(0), d121 = svdup_u16(0), d122 = svdup_u16(0);
		{
			svst1(pred, &sum_120[snp_Z], d120);

			svst1(pred, &sum_121[snp_Z], d121);

			svst1(pred, &sum_122[snp_Z], d122);
		}

		// Inference of counts for genotypes {2,0,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d200, d201, d202;
		{
			svuint16_t vTW200 = svld1(pred, row0_YZ + base_Y + snp_Z);
			d200 = svsub_u16_x(pred, vTW200, svadd_u16_x(pred, s000, s100));
			svst1(pred, &sum_200[snp_Z], d200);

			svuint16_t vTW201 = svld1(pred, row1_YZ + base_Y + snp_Z);
			d201 = svsub_u16_x(pred, vTW201, svadd_u16_x(pred, s001, s101));
			svst1(pred, &sum_201[snp_Z], d201);

			svuint16_t d202 = svsub_u16_x(pred, svdup_u16(twoWay_202), svadd_u16_x(pred, d200, d201));
			svst1(pred, &sum_202[snp_Z], d202);
		}

		// Inference of counts for genotypes {2,1,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d210, d211, d212;	
		{
			svuint16_t vTW210 = svld1(pred, row3_YZ + base_Y + snp_Z);
			d210 = svsub_u16_x(pred, vTW210, svadd_u16_x(pred, s010, s110));
			svst1(pred, &sum_210[snp_Z], d210);

			svuint16_t vTW211 = svld1(pred, row4_YZ + base_Y + snp_Z);
			d211 = svsub_u16_x(pred, vTW211, svadd_u16_x(pred, s011, s111));
			svst1(pred, &sum_211[snp_Z], d211);

			d212 = svsub_u16_x(pred, svdup_u16(twoWay_212), svadd_u16_x(pred, d210, d211));
			svst1(pred, &sum_212[snp_Z], d212);
		}

		// Inference of counts for genotypes {2,2,:} using counts for second-order genotypes including SNPs Y and Z
		svuint16_t d220, d221, d222;
		{
			svuint16_t vTW220 = svld1(pred, row6_YZ + base_Y + snp_Z);
			d220 = svsub_u16_x(pred, vTW220, svadd_u16_x(pred, d020, d120));
			svst1(pred, &sum_220[snp_Z], d220);

			svuint16_t vTW221 = svld1(pred, row7_YZ + base_Y + snp_Z);
			d221 = svsub_u16_x(pred, vTW221, svadd_u16_x(pred, d021, d121));
			svst1(pred, &sum_221[snp_Z], d221);

			d222 = svsub_u16_x(pred, svdup_u16(twoWay_222), svadd_u16_x(pred, d220, d221));
			svst1(pred, &sum_222[snp_Z], d222);
		}

		// Stores counts of genotypes that include the processed base genotypes
		svst1(pred, &sum_000[snp_Z], s000);
		svst1(pred, &sum_001[snp_Z], s001);
		svst1(pred, &sum_010[snp_Z], s010);
		svst1(pred, &sum_011[snp_Z], s011);
		svst1(pred, &sum_100[snp_Z], s100);
		svst1(pred, &sum_101[snp_Z], s101);
		svst1(pred, &sum_110[snp_Z], s110);
		svst1(pred, &sum_111[snp_Z], s111);

	}
}

