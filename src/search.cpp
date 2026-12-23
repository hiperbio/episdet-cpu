#include "search.hpp"

#include <iostream>
#include <climits>
#include <cstring>
#include <math.h>
#include <stdio.h>
#include <float.h>
#include <stdint.h>
#include <mpi.h>
#include <omp.h>

#include "vector.hpp"
#include "scoring.hpp"

// Coodinator <-> Workers communication tags
#define TAG_REQUEST 0
#define TAG_WORK    1

/* Constructs the contingency tables for all second-order interactions resulting from combining two arbitrary blocks of SNPs */
static void construct2wayTablesPerSampleType(int start_A, int start_B, uint32_t* data, int numPacks, uint16_t* contTab2way, uint32_t maskRelevantBitsSet) {

	constexpr int bufferSize = 1024;

	#pragma omp parallel
	{
		uint16_t blockBuffer[9][bufferSize];
		int pairIndices[bufferSize];
		int blockCount = 0;

		#pragma omp for schedule(dynamic)
		for (int snp_A_idx = 0; snp_A_idx < B_SIZE; snp_A_idx++) {
			uint32_t *snp_A = &data[(start_A + snp_A_idx) * numPacks * 2];
			for (int snp_B_idx = 0; snp_B_idx < B_SIZE; snp_B_idx++) {

				uint16_t counts[9] = {0};
				uint32_t *snp_B = &data[(start_B + snp_B_idx) * numPacks * 2];

				int pack_i;

				// Computes second-order counts pertaining to a pair of SNPs

				for (pack_i = 0; pack_i < 2 * (numPacks - 1); pack_i += 2) {

					uint32_t a0 = snp_A[pack_i];
					uint32_t a1 = snp_A[pack_i + 1];
					uint32_t a2 = ~(a0 | a1);

					uint32_t b0 = snp_B[pack_i];
					uint32_t b1 = snp_B[pack_i + 1];
					uint32_t b2 = ~(b0 | b1);

					counts[0] += __builtin_popcount(a0 & b0);
					counts[1] += __builtin_popcount(a0 & b1);
					counts[2] += __builtin_popcount(a0 & b2);
					counts[3] += __builtin_popcount(a1 & b0);
					counts[4] += __builtin_popcount(a1 & b1);
					counts[5] += __builtin_popcount(a1 & b2);
					counts[6] += __builtin_popcount(a2 & b0);
					counts[7] += __builtin_popcount(a2 & b1);
					counts[8] += __builtin_popcount(a2 & b2);
				}

				uint32_t a0 = snp_A[pack_i];
				uint32_t a1 = snp_A[pack_i + 1];
				uint32_t a2 = (~(a0 | a1)) & maskRelevantBitsSet;

				uint32_t b0 = snp_B[pack_i];
				uint32_t b1 = snp_B[pack_i + 1];
				uint32_t b2 = (~(b0 | b1)) & maskRelevantBitsSet;

				counts[0] += __builtin_popcount(a0 & b0);
				counts[1] += __builtin_popcount(a0 & b1);
				counts[2] += __builtin_popcount(a0 & b2);
				counts[3] += __builtin_popcount(a1 & b0);
				counts[4] += __builtin_popcount(a1 & b1);
				counts[5] += __builtin_popcount(a1 & b2);
				counts[6] += __builtin_popcount(a2 & b0);
				counts[7] += __builtin_popcount(a2 & b1);
				counts[8] += __builtin_popcount(a2 & b2);

				// Saves the computed counts into thread-local buffer
				for (int genIdx = 0; genIdx < 9; genIdx++) {
					blockBuffer[genIdx][blockCount] = counts[genIdx];
				}
				// Computes the global SNP pair index
				int globalIndex = snp_A_idx * B_SIZE + snp_B_idx;
				pairIndices[blockCount] = globalIndex;
				blockCount++;

				// Flushes the local buffer when it is full
				if (blockCount == bufferSize) {
					for (int genIdx = 0; genIdx < 9; genIdx++) {
						for (int i = 0; i < bufferSize; i++) {
							int idx = pairIndices[i];
							contTab2way[genIdx * B_SIZE * B_SIZE + idx] = blockBuffer[genIdx][i];
						}
					}
					blockCount = 0;
				}
			}
		}
		// Flushes the computed counts pertaining to any remaining SNP pairs
		for (int genIdx = 0; genIdx < 9; genIdx++) {
			for (int i = 0; i < blockCount; i++) {
				int idx = pairIndices[i];
				contTab2way[genIdx * B_SIZE * B_SIZE + idx] = blockBuffer[genIdx][i];
			}
		}
	}
}

/* Constructs second-order contingency tables for controls and cases */
static void construct2wayTables(int start_A, int start_B, uint32_t* dataControls, uint32_t* dataCases, int numPacksControls, int numPacksCases, uint16_t* contTab2wayControls, uint16_t* contTab2wayCases, uint32_t maskRelevantBitsSetControls, uint32_t maskRelevantBitsSetCases) {

	// Processes controls
	construct2wayTablesPerSampleType(start_A, start_B, dataControls, numPacksControls, contTab2wayControls, maskRelevantBitsSetControls);

	// Processes cases
	construct2wayTablesPerSampleType(start_A, start_B, dataCases, numPacksCases, contTab2wayCases, maskRelevantBitsSetCases);
}

/* Coordinator */
void* epistasisDetectionSearch_coordinator(void* arg) {
	int sz, rank;
	MPI_Comm_size(MPI_COMM_WORLD, &sz);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	int numActiveWorkers = sz;	

	int numSNPsWithPadding = *((int*)arg);

	int start_X = 0;
	int start_Y = 0;
	int start_Z = 0;

	while ( numActiveWorkers > 0 )
	{
		MPI_Status mpiStatus;
		MPI_Recv(NULL, 0, MPI_INT, MPI_ANY_SOURCE, TAG_REQUEST, MPI_COMM_WORLD, &mpiStatus);
		int slaveRank = mpiStatus.MPI_SOURCE;

		unsigned long long start_X_and_Y_and_Z;

		if(start_X < numSNPsWithPadding)
		{
			start_X_and_Y_and_Z = (((unsigned long long int) start_X) << 0) | (((unsigned long long int) start_Y) << 21) | (((unsigned long long int) start_Z) << 42);

			start_Z += B_SIZE;
			if(start_Z >= numSNPsWithPadding) {     
				start_Y += B_SIZE;
				start_Z = start_Y;
			}

			if(start_Y >= numSNPsWithPadding) {
				start_X += B_SIZE;
				start_Y = start_X;
				start_Z = start_Y;
			}
		}

		else {

			unsigned long long stopWorker = 0xffffffffffffffff;
			start_X_and_Y_and_Z = stopWorker;

			numActiveWorkers--;
		}

		MPI_Send(&start_X_and_Y_and_Z, 1, MPI_UNSIGNED_LONG_LONG , slaveRank, TAG_WORK, MPI_COMM_WORLD);
	}

	return NULL;
}

/* Worker */
void epistasisDetectionSearch_worker(uint32_t* datasetControls, uint32_t* datasetCases, int numControls, int numCases, int numSnps, int numSamples, const float* lgammaTable, const float* partialScoresTable, int* snp_map, float* bestScore_output, int* bestComb_output)
{
	int mpi_world_size, mpi_world_rank;
	MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);
	MPI_Comm_rank(MPI_COMM_WORLD, &mpi_world_rank);
	
	int numThreads = omp_get_max_threads();
	
	float bestScore = FLT_MAX;
	int bestComb[3];

	bestComb[0] = INT_MAX;
	bestComb[1] = INT_MAX;
	bestComb[2] = INT_MAX;

	int start_X = 0;
	int start_Y = 0;
	int start_Z = 0;

	unsigned long long start_X_and_Y_and_Z;

	int numPacksCases_32bit = ceil((1.0*(numCases))/32.0);
	int numPacksControls_32bit = ceil((1.0*(numControls))/32.0);

	int numPacksCases = ceil((1.0*(numCases))/16.0);
	int numPacksControls = ceil((1.0*(numControls))/16.0);

	int numSNPsWithPadding = ((int) ((numSnps + B_SIZE - 1) / B_SIZE)) * B_SIZE; 

	int ret = 0;

	uint16_t *datasetControls_compressed_X0_Y;
	uint16_t *datasetControls_compressed_X1_Y;
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetControls_compressed_X0_Y), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksControls * 2);     
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetControls_compressed_X1_Y), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksControls * 2);

	uint16_t *datasetCases_compressed_X0_Y;
	uint16_t *datasetCases_compressed_X1_Y;
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetCases_compressed_X0_Y), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksCases * 2);
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetCases_compressed_X1_Y), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksCases * 2);

	uint16_t *datasetControls_compressed_X0_Z;
	uint16_t *datasetControls_compressed_X1_Z;
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetControls_compressed_X0_Z), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksControls * 2);     
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetControls_compressed_X1_Z), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksControls * 2);

	uint16_t *datasetCases_compressed_X0_Z;
	uint16_t *datasetCases_compressed_X1_Z;
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetCases_compressed_X0_Z), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksCases * 2);
	ret |= posix_memalign(reinterpret_cast<void**>(&datasetCases_compressed_X1_Z), 256, sizeof(uint16_t) * numThreads * B_SIZE * numPacksCases * 2);

        if(ret != 0) {
                printf("There was a problem allocating memory for the compressed data arrays.\n");
        }

	ret = 0;

	uint16_t* contTab2wayControls_XY;  
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayControls_XY), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);
	uint16_t* contTab2wayControls_XZ;  
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayControls_XZ), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);
	uint16_t* contTab2wayControls_YZ;  
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayControls_YZ), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);

	uint16_t* contTab2wayCases_XY;     
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayCases_XY), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);
	uint16_t* contTab2wayCases_XZ;     
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayCases_XZ), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);
	uint16_t* contTab2wayCases_YZ;     
	ret |= posix_memalign(reinterpret_cast<void**>(&contTab2wayCases_YZ), 256, sizeof(uint16_t) * B_SIZE * B_SIZE * 9);

	if(ret != 0) {
		printf("There was a problem allocating memory for the second-order contingency tables.\n");
	}

	MPI_Status stat;

	while (1)
	{

		// Requests instructions from the coordinator
		MPI_Send (NULL, 0 , MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);

		// Receives instructions from the coordinator
		MPI_Recv (&start_X_and_Y_and_Z , 1, MPI_UNSIGNED_LONG_LONG, 0, TAG_WORK, MPI_COMM_WORLD, &stat);

		// Cheks if there is no more data to process
		if (start_X_and_Y_and_Z == 0xffffffffffffffff) {
			break;
		}

		unsigned long long mask_21bits = (1ULL << 21) - 1;

		start_X = start_X_and_Y_and_Z & mask_21bits;
		start_Y = (start_X_and_Y_and_Z >> 21) & mask_21bits;
		start_Z = (start_X_and_Y_and_Z >> 42) & mask_21bits;

		// Prints indices of the blocks being processed and the number of blocks
		std::cout << "Loop iteration X=" << (int) (start_X / B_SIZE) << " and Y=" << (int) (start_Y / B_SIZE) << " and Z=" << (int) (start_Z / B_SIZE) << " out of " << (int) (numSNPsWithPadding / B_SIZE) << std::endl;

		// Masks where the bits not set represent padding bits
		uint maskRelevantBitsSetControls = (~0u) >> (numPacksControls_32bit * 32 - numControls); 
		uint maskRelevantBitsSetCases = (~0u) >> (numPacksCases_32bit * 32 - numCases);

		construct2wayTables(start_X, start_Y, datasetControls, datasetCases, numPacksControls_32bit, numPacksCases_32bit, contTab2wayControls_XY, contTab2wayCases_XY, maskRelevantBitsSetControls, maskRelevantBitsSetCases);
		construct2wayTables(start_X, start_Z, datasetControls, datasetCases, numPacksControls_32bit, numPacksCases_32bit, contTab2wayControls_XZ, contTab2wayCases_XZ, maskRelevantBitsSetControls, maskRelevantBitsSetCases);
		construct2wayTables(start_Y, start_Z, datasetControls, datasetCases, numPacksControls_32bit, numPacksCases_32bit, contTab2wayControls_YZ, contTab2wayCases_YZ, maskRelevantBitsSetControls, maskRelevantBitsSetCases);

		// Thread-level locally best found score and corresponding combination of SNPs
		float bestScore_threads[numThreads]; 
		int bestComb_threads[numThreads * 3]; 

		for(int i=0; i < numThreads; i++) {

			bestScore_threads[i] = FLT_MAX;

			bestComb_threads[i * 3 + 0] = INT_MAX;
			bestComb_threads[i * 3 + 1] = INT_MAX;
			bestComb_threads[i * 3 + 2] = INT_MAX;
		}

		#pragma omp parallel
		{
			__attribute__((aligned(256))) uint16_t __restrict sum_000_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_001_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_010_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_011_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_100_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_101_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_110_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_111_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_002_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_012_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_020_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_021_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_022_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_102_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_112_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_120_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_121_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_122_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_200_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_201_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_202_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_210_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_211_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_212_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_220_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_221_controls[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_222_controls[B_SIZE];

			__attribute__((aligned(256))) uint16_t __restrict sum_000_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_001_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_010_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_011_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_100_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_101_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_110_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_111_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_002_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_012_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_020_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_021_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_022_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_102_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_112_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_120_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_121_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_122_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_200_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_201_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_202_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_210_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_211_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_212_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_220_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_221_cases[B_SIZE];
			__attribute__((aligned(256))) uint16_t __restrict sum_222_cases[B_SIZE];

			__attribute__((aligned(256))) float score[B_SIZE];

			int tid = omp_get_thread_num();

			float scoreInit_1zero = lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_1zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];

			float scoreInit_2zero = lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];
			scoreInit_2zero += lgammaTable[1] - lgammaTable[0] - lgammaTable[0];


			#pragma omp for schedule(dynamic)	
			for(int snp_X = 0; snp_X < B_SIZE; snp_X++)
			{
				uint32_t *SNP_X_data_controls = &datasetControls[(start_X + snp_X)*numPacksControls_32bit*2];
				uint32_t *SNP_X_data_cases = &datasetCases[(start_X + snp_X)*numPacksCases_32bit*2];

				uint32_t count_controls_gen0 = 0;
				uint32_t count_controls_gen1 = 0;
				uint32_t count_cases_gen0 = 0;
				uint32_t count_cases_gen1 = 0;

				// Counts the occurrences of two genotypes for controls
				for(int p = 0; p < 2 * numPacksControls_32bit; p+=2)
				{
					count_controls_gen0 += __builtin_popcount(SNP_X_data_controls[p]);
					count_controls_gen1 += __builtin_popcount(SNP_X_data_controls[p + 1]);
				}

				// Counts the occurrences of two genotypes for cases
				for(int p = 0; p < 2 * numPacksCases_32bit; p+=2)
				{
					count_cases_gen0 += __builtin_popcount(SNP_X_data_cases[p]);
					count_cases_gen1 += __builtin_popcount(SNP_X_data_cases[p + 1]);

				}

				int count_controls_gen0_numPacks = (count_controls_gen0 + 15) / 16;
				int count_controls_gen1_numPacks = (count_controls_gen1 + 15) / 16;
				int count_cases_gen0_numPacks = (count_cases_gen0 + 15) / 16;
				int count_cases_gen1_numPacks = (count_cases_gen1 + 15) / 16;

				uint16_t * datasetControls_compressed_X0_Y_local = datasetControls_compressed_X0_Y + tid * B_SIZE * numPacksControls * 2;
				uint16_t * datasetControls_compressed_X1_Y_local = datasetControls_compressed_X1_Y + tid * B_SIZE * numPacksControls * 2;
				uint16_t * datasetCases_compressed_X0_Y_local = datasetCases_compressed_X0_Y + tid * B_SIZE * numPacksCases * 2;
				uint16_t * datasetCases_compressed_X1_Y_local = datasetCases_compressed_X1_Y + tid * B_SIZE * numPacksCases * 2;
				uint16_t * datasetControls_compressed_X0_Z_local = datasetControls_compressed_X0_Z + tid * B_SIZE * numPacksControls * 2;
				uint16_t * datasetControls_compressed_X1_Z_local = datasetControls_compressed_X1_Z + tid * B_SIZE * numPacksControls * 2;
				uint16_t * datasetCases_compressed_X0_Z_local = datasetCases_compressed_X0_Z + tid * B_SIZE * numPacksCases * 2;
				uint16_t * datasetCases_compressed_X1_Z_local = datasetCases_compressed_X1_Z + tid * B_SIZE * numPacksCases * 2;

				// Controls - Block of SNPs Y
				memset(datasetControls_compressed_X0_Y_local, 0, sizeof(uint16_t) * B_SIZE * count_controls_gen0_numPacks * 2);         
				memset(datasetControls_compressed_X1_Y_local, 0, sizeof(uint16_t) * B_SIZE * count_controls_gen1_numPacks * 2);

				// Cases - Block of SNPs Y
				memset(datasetCases_compressed_X0_Y_local, 0, sizeof(uint16_t) * B_SIZE * count_cases_gen0_numPacks * 2);
				memset(datasetCases_compressed_X1_Y_local, 0, sizeof(uint16_t) * B_SIZE * count_cases_gen1_numPacks * 2);

				// Controls - Block of SNPs Z
				memset(datasetControls_compressed_X0_Z_local, 0, sizeof(uint16_t) * B_SIZE * count_controls_gen0_numPacks * 2);         
				memset(datasetControls_compressed_X1_Z_local, 0, sizeof(uint16_t) * B_SIZE * count_controls_gen1_numPacks * 2);
				// Cases - Block of SNPs Z
				memset(datasetCases_compressed_X0_Z_local, 0, sizeof(uint16_t) * B_SIZE * count_cases_gen0_numPacks * 2);
				memset(datasetCases_compressed_X1_Z_local, 0, sizeof(uint16_t) * B_SIZE * count_cases_gen1_numPacks * 2);

				int vl = get_num_vec_lanes();
				int numSnpBlocks = B_SIZE / vl;	

				// Filters two blocks of SNPs (Y and Z) based on two genotypes of SNP X
				for(int iter = 0; iter < 2; iter++) {

					uint16_t *datasetControls_compressed_X0;
					uint16_t *datasetControls_compressed_X1;
					uint16_t *datasetCases_compressed_X0;
					uint16_t *datasetCases_compressed_X1;
					int start_snpToProcess;

					int snpToProcess_inBlock_start = 0;

					if(iter == 0) {	// Block of SNPs Y
						datasetControls_compressed_X0 = datasetControls_compressed_X0_Y_local;
						datasetControls_compressed_X1 = datasetControls_compressed_X1_Y_local;
						datasetCases_compressed_X0 = datasetCases_compressed_X0_Y_local;
						datasetCases_compressed_X1 = datasetCases_compressed_X1_Y_local;
						start_snpToProcess = start_Y;

						if(start_X == start_Y) {
							snpToProcess_inBlock_start = snp_X + 1;       
						}
					}
					else {			// Block of SNPs Z
						datasetControls_compressed_X0 = datasetControls_compressed_X0_Z_local;
						datasetControls_compressed_X1 = datasetControls_compressed_X1_Z_local;
						datasetCases_compressed_X0 = datasetCases_compressed_X0_Z_local;
						datasetCases_compressed_X1 = datasetCases_compressed_X1_Z_local;		
						start_snpToProcess = start_Z;				

						if(start_X == start_Z) {
							snpToProcess_inBlock_start = snp_X + 1;        
						}
					}

					datasetControls_compressed_X0 = (uint16_t *) __builtin_assume_aligned(datasetControls_compressed_X0, 256);
					datasetControls_compressed_X1 = (uint16_t *) __builtin_assume_aligned(datasetControls_compressed_X1, 256);
					datasetCases_compressed_X0 = (uint16_t *) __builtin_assume_aligned(datasetCases_compressed_X0, 256);
					datasetCases_compressed_X1 = (uint16_t *) __builtin_assume_aligned(datasetCases_compressed_X1, 256);


					for(int snpToProcess = snpToProcess_inBlock_start; snpToProcess < B_SIZE; snpToProcess++)
					{
					
						int snp_Y_divByVL = snpToProcess / vl;
						int snp_Y_remVL = snpToProcess % vl;

						uint32_t *SNP_Y_data_controls = &datasetControls[(start_snpToProcess + snpToProcess) * numPacksControls_32bit * 2];
						uint32_t *SNP_Y_data_cases = &datasetCases[(start_snpToProcess + snpToProcess) * numPacksCases_32bit * 2];

						// Controls

						int index_gen0 = 0;
						int index_gen1 = 0;


						if(count_controls_gen0_numPacks > 0) {
							for(int p = 0; p < 2 * numPacksControls_32bit; p+=2)
							{

								uint32_t y_gen0 = SNP_Y_data_controls[p];
								uint32_t y_gen1 = SNP_Y_data_controls[p+1];

								uint32_t x_gen0 = SNP_X_data_controls[p];

								while (x_gen0 != 0)   
								{

									int bitPos = index_gen0 & 15;
									int intIndex = index_gen0 >> 4;

									int index_X0_y0 = 0 * numSnpBlocks * count_controls_gen0_numPacks * vl + snp_Y_divByVL * count_controls_gen0_numPacks * vl + (intIndex * vl) + snp_Y_remVL;
									int index_X0_y1 = 1 * numSnpBlocks * count_controls_gen0_numPacks * vl + snp_Y_divByVL * count_controls_gen0_numPacks * vl + (intIndex * vl) + snp_Y_remVL;

									unsigned int leastSignificantBit = __builtin_ctz(x_gen0);	

									uint32_t y_and_one_y0 = (y_gen0 >> leastSignificantBit) & 1u;	
									datasetControls_compressed_X0[index_X0_y0] = datasetControls_compressed_X0[index_X0_y0] | (y_and_one_y0 << bitPos);

									uint32_t y_and_one_y1 = (y_gen1 >> leastSignificantBit) & 1u;
									datasetControls_compressed_X0[index_X0_y1] = datasetControls_compressed_X0[index_X0_y1] | (y_and_one_y1 << bitPos);

									index_gen0++;

									x_gen0 &= ~(1u << leastSignificantBit);
								}
							}
						}

						if(count_controls_gen1_numPacks > 0) {

							for(int p = 0; p < 2 * numPacksControls_32bit; p+=2)
							{

								uint32_t y_gen0 = SNP_Y_data_controls[p];
								uint32_t y_gen1 = SNP_Y_data_controls[p+1];

								uint32_t x_gen1 = SNP_X_data_controls[p + 1];

								while (x_gen1 != 0)
								{

									int bitPos = index_gen1 & 15;
									int intIndex = index_gen1 >> 4;

									int index_X1_y0 = 0 * numSnpBlocks * count_controls_gen1_numPacks * vl + snp_Y_divByVL * count_controls_gen1_numPacks * vl + (intIndex * vl) + snp_Y_remVL;
									int index_X1_y1 = 1 * numSnpBlocks * count_controls_gen1_numPacks * vl + snp_Y_divByVL * count_controls_gen1_numPacks * vl + (intIndex * vl) + snp_Y_remVL;

									unsigned int leastSignificantBit = __builtin_ctz(x_gen1);

									uint32_t y_and_one_y0 = (y_gen0 >> leastSignificantBit) & 1u;
									datasetControls_compressed_X1[index_X1_y0] = datasetControls_compressed_X1[index_X1_y0] | (y_and_one_y0 << bitPos);

									uint32_t y_and_one_y1 = (y_gen1 >> leastSignificantBit) & 1u;
									datasetControls_compressed_X1[index_X1_y1] = datasetControls_compressed_X1[index_X1_y1] | (y_and_one_y1 << bitPos);

									index_gen1++;

									x_gen1 &= ~(1u << leastSignificantBit);
								}
							}	
						}

						// Cases

						index_gen0 = 0;
						index_gen1 = 0;

						if(count_cases_gen0_numPacks > 0) {

							for(int p = 0; p < 2 * numPacksCases_32bit; p+=2)
							{

								uint32_t y_gen0 = SNP_Y_data_cases[p];
								uint32_t y_gen1 = SNP_Y_data_cases[p+1];

								uint32_t x_gen0 = SNP_X_data_cases[p];

								while (x_gen0 != 0)   
								{

									int bitPos = index_gen0 & 15;
									int intIndex = index_gen0 >> 4;

									int index_X0_y0 = 0 * numSnpBlocks * count_cases_gen0_numPacks * vl + snp_Y_divByVL * count_cases_gen0_numPacks * vl + (intIndex * vl) + snp_Y_remVL;
									int index_X0_y1 = 1 * numSnpBlocks * count_cases_gen0_numPacks * vl + snp_Y_divByVL * count_cases_gen0_numPacks * vl + (intIndex * vl) + snp_Y_remVL;

									unsigned int leastSignificantBit = __builtin_ctz(x_gen0);	

									uint32_t y_and_one_y0 = (y_gen0 >> leastSignificantBit) & 1u;
									datasetCases_compressed_X0[index_X0_y0] = datasetCases_compressed_X0[index_X0_y0] | (y_and_one_y0 << bitPos);

									uint32_t y_and_one_y1 = (y_gen1 >> leastSignificantBit) & 1u;
									datasetCases_compressed_X0[index_X0_y1] = datasetCases_compressed_X0[index_X0_y1] | (y_and_one_y1 << bitPos);

									index_gen0++;

									x_gen0 &= ~(1u << leastSignificantBit);
								}
							}
						}

						if(count_cases_gen1_numPacks > 0) {

							for(int p = 0; p < 2 * numPacksCases_32bit; p+=2)
							{

								uint32_t y_gen0 = SNP_Y_data_cases[p];
								uint32_t y_gen1 = SNP_Y_data_cases[p+1];

								uint32_t x_gen1 = SNP_X_data_cases[p + 1];

								while (x_gen1 != 0)   
								{

									int bitPos = index_gen1 & 15;
									int intIndex = index_gen1 >> 4;

									int index_X1_y0 = 0 * numSnpBlocks * count_cases_gen1_numPacks * vl + snp_Y_divByVL * count_cases_gen1_numPacks * vl + (intIndex * vl) + snp_Y_remVL;
									int index_X1_y1 = 1 * numSnpBlocks * count_cases_gen1_numPacks * vl + snp_Y_divByVL * count_cases_gen1_numPacks * vl + (intIndex * vl) + snp_Y_remVL;

									unsigned int leastSignificantBit = __builtin_ctz(x_gen1);	

									uint32_t y_and_one_y0 = (y_gen0 >> leastSignificantBit) & 1u;
									datasetCases_compressed_X1[index_X1_y0] = datasetCases_compressed_X1[index_X1_y0] | (y_and_one_y0 << bitPos);

									uint32_t y_and_one_y1 = (y_gen1 >> leastSignificantBit) & 1u;
									datasetCases_compressed_X1[index_X1_y1] = datasetCases_compressed_X1[index_X1_y1] | (y_and_one_y1 << bitPos);

									index_gen1++;

									x_gen1 &= ~(1u << leastSignificantBit);
								}

							}
						}
					}
				}

				int snp_Y_after_X = 0;	// snp_Y starts at 0 by default		

				if(start_X == start_Y) {
					snp_Y_after_X = snp_X + 1;	
				}

				void (*vector_loop_controls_funcPtr)(
						const uint16_t * __restrict,
						const uint16_t * __restrict,
						const uint16_t * __restrict,
						const uint16_t * __restrict,

						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,

						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,

						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						int , int ,
						int ,   
                                                int,	
						int ,      
						int );     

				void (*vector_loop_cases_funcPtr)(
						const uint16_t * __restrict,
						const uint16_t * __restrict,
						const uint16_t * __restrict,
						const uint16_t * __restrict,

						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,

						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,
						uint16_t * __restrict , uint16_t * __restrict , uint16_t * __restrict ,

						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						int , int ,
						int , 
                                                int,	
						int ,      
						int );       

				// Selects the vector processing function to use for processing controls
				if((count_controls_gen0 == 0) && (count_controls_gen1 == 0)) {
					vector_loop_controls_funcPtr = vector_loop_skip_x0_and_x1;
				}
				else if(count_controls_gen0 == 0) {
					vector_loop_controls_funcPtr = vector_loop_skip_x0;
				}
				else if(count_controls_gen1 == 0) {
					vector_loop_controls_funcPtr = vector_loop_skip_x1;
				}
				else {
					vector_loop_controls_funcPtr = vector_loop;
				}

				// Selects the vector processing function to use for processing cases 
				if((count_cases_gen0 == 0) && (count_cases_gen1 == 0)) {
					vector_loop_cases_funcPtr = vector_loop_skip_x0_and_x1;
				}
				else if(count_cases_gen0 == 0) {
					vector_loop_cases_funcPtr = vector_loop_skip_x0;
				}
				else if(count_cases_gen1 == 0) {
					vector_loop_cases_funcPtr = vector_loop_skip_x1;
				}
				else {
					vector_loop_cases_funcPtr = vector_loop;
				}

				void (*scoreFun_funcPtr) (   
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,

						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,


						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,

						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,
						const uint16_t * __restrict , const uint16_t * __restrict , const uint16_t * __restrict ,

						const float* ,
						float* ,
						int, 
						float,
						int,
						const float*,		
						bool,
						bool,
						bool	);

				scoreFun_funcPtr = scoreFun;
				float scoreInit_val = 0.0f;

				// Selects scoring function implementation to use
				if(((count_controls_gen0 + count_cases_gen0) == 0) && ((count_controls_gen1 + count_cases_gen1) == 0)) {
					scoreFun_funcPtr = scoreFun_skip_x0_and_x1;
					scoreInit_val = scoreInit_2zero;
				}
				else if((count_controls_gen0 + count_cases_gen0) == 0) {
					scoreFun_funcPtr = scoreFun_skip_x0;
					scoreInit_val = scoreInit_1zero;
				}
				else if((count_controls_gen1 + count_cases_gen1) == 0) {
					scoreFun_funcPtr = scoreFun_skip_x1;
					scoreInit_val = scoreInit_1zero;

				}

				for(int snp_Y = snp_Y_after_X; snp_Y < B_SIZE; snp_Y++)
				{

					int snp_Z_from_Y = 0;
					if(start_Z == start_Y) {
						snp_Z_from_Y = snp_Y + 1;
					}

					vector_loop_controls_funcPtr(datasetControls_compressed_X0_Y_local, datasetControls_compressed_X1_Y_local,  
							datasetControls_compressed_X0_Z_local, datasetControls_compressed_X1_Z_local, 
							// Base counts outputs (each of length numSnps)
							sum_000_controls, sum_001_controls,
							sum_010_controls, sum_011_controls,
							sum_100_controls, sum_101_controls,
							sum_110_controls, sum_111_controls,
							// Derived counts outputs
							sum_002_controls, sum_012_controls,
							sum_020_controls, sum_021_controls, sum_022_controls,
							sum_102_controls, sum_112_controls,
							sum_120_controls, sum_121_controls, sum_122_controls,
							sum_200_controls, sum_201_controls, sum_202_controls,
							sum_210_controls, sum_211_controls, sum_212_controls,
							sum_220_controls, sum_221_controls, sum_222_controls,
							contTab2wayControls_XY, contTab2wayControls_XZ, contTab2wayControls_YZ,
							count_controls_gen0_numPacks, count_controls_gen1_numPacks, B_SIZE,     
							snp_X,  // Relative to start_X
                                                        snp_Y,  // Relative to start_Y. 
							snp_Z_from_Y);

					vector_loop_cases_funcPtr(
							datasetCases_compressed_X0_Y_local, datasetCases_compressed_X1_Y_local, 
							datasetCases_compressed_X0_Z_local, datasetCases_compressed_X1_Z_local,
							// Base counts outputs (each of length numSnps)
							sum_000_cases, sum_001_cases,
							sum_010_cases, sum_011_cases,
							sum_100_cases, sum_101_cases,
							sum_110_cases, sum_111_cases,
							// Derived counts outputs
							sum_002_cases, sum_012_cases,
							sum_020_cases, sum_021_cases, sum_022_cases,
							sum_102_cases, sum_112_cases,
							sum_120_cases, sum_121_cases, sum_122_cases,
							sum_200_cases, sum_201_cases, sum_202_cases,
							sum_210_cases, sum_211_cases, sum_212_cases,
							sum_220_cases, sum_221_cases, sum_222_cases,
							contTab2wayCases_XY, contTab2wayCases_XZ, contTab2wayCases_YZ,
							count_cases_gen0_numPacks, count_cases_gen1_numPacks, B_SIZE,     
							snp_X,       // Relative to start_X
                                                        snp_Y,  // Relative to start_Y. 
							snp_Z_from_Y); 


					int remaining = numSnps - start_Z;
					int endBlockIdx = (remaining < B_SIZE) ? remaining : B_SIZE;


					uint32_t derived_controls_gen2 = numControls - (count_controls_gen0 + count_controls_gen1);
					uint32_t derived_cases_gen2 = numCases - (count_cases_gen0 + count_cases_gen1);

					bool useLgammaTable_gen0 = (count_controls_gen0 >= MAX_COUNT) || (count_cases_gen0 >= MAX_COUNT);
					bool useLgammaTable_gen1 = (count_controls_gen1 >= MAX_COUNT) || (count_cases_gen1 >= MAX_COUNT);
					bool useLgammaTable_gen2 = (derived_controls_gen2 >= MAX_COUNT) || (derived_cases_gen2 >= MAX_COUNT);

					scoreFun_funcPtr(
							sum_000_controls,  sum_001_controls,
							sum_010_controls,  sum_011_controls,
							sum_100_controls,  sum_101_controls,
							sum_110_controls,  sum_111_controls,

							sum_002_controls,  sum_012_controls,
							sum_020_controls,  sum_021_controls,  sum_022_controls,
							sum_102_controls,  sum_112_controls,
							sum_120_controls,  sum_121_controls,  sum_122_controls,
							sum_200_controls,  sum_201_controls,  sum_202_controls,
							sum_210_controls,  sum_211_controls,  sum_212_controls,
							sum_220_controls,  sum_221_controls,  sum_222_controls,

							sum_000_cases,  sum_001_cases,
							sum_010_cases,  sum_011_cases,
							sum_100_cases,  sum_101_cases,
							sum_110_cases,  sum_111_cases,

							sum_002_cases,  sum_012_cases,
							sum_020_cases,  sum_021_cases,  sum_022_cases,
							sum_102_cases,  sum_112_cases,
							sum_120_cases,  sum_121_cases,  sum_122_cases,
							sum_200_cases,  sum_201_cases,  sum_202_cases,
							sum_210_cases,  sum_211_cases,  sum_212_cases,
							sum_220_cases,  sum_221_cases,  sum_222_cases,

							lgammaTable,
							score,
							snp_Z_from_Y,
							scoreInit_val,
							endBlockIdx,
							partialScoresTable,
							useLgammaTable_gen0,
							useLgammaTable_gen1,
							useLgammaTable_gen2);


					#pragma omp simd
					for(int snp_Z = snp_Z_from_Y; snp_Z < B_SIZE; snp_Z++) {

						score[snp_Z] = fabsf(score[snp_Z]); 	

						if(score[snp_Z] < bestScore_threads[tid]) {   

							bestScore_threads[tid] = score[snp_Z];

							bestComb_threads[tid * 3 + 0] = start_X + snp_X;
							bestComb_threads[tid * 3 + 1] = start_Y + snp_Y;
							bestComb_threads[tid * 3 + 2] = start_Z + snp_Z;
						}


					}	// End of loop iterating SNP Z

				}	// End of loop iterating SNP Y

			}	// End of loop iterating SNP X

		}	// End of OpenMP parallel region


		for(int i_thread=0; i_thread < numThreads; i_thread++) {	

			if(bestScore_threads[i_thread] < bestScore) {
				bestScore = bestScore_threads[i_thread];
				bestComb[0] = bestComb_threads[i_thread * 3 + 0];
				bestComb[1] = bestComb_threads[i_thread * 3 + 1];
				bestComb[2] = bestComb_threads[i_thread * 3 + 2];
			}
		}

	}	// End of while loop


	// Reduces between MPI processes

	float * scorePerMpiProcess;
	int * solPerMpiProcess;

	scorePerMpiProcess = (float *)malloc(mpi_world_size*1*sizeof(float));
	solPerMpiProcess = (int *)malloc(mpi_world_size*3*sizeof(int));

	// Gets the best score found on each MPI process
	MPI_Gather( &bestScore, 1, MPI_FLOAT, scorePerMpiProcess, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

	// Gets the indices associated with each score
	MPI_Gather( bestComb, 3, MPI_INT, solPerMpiProcess, 3, MPI_INT, 0, MPI_COMM_WORLD);

	float scoreAllMpiProcesses = FLT_MAX;
	int solAllMpiProcesses[3];

	solAllMpiProcesses[0] = INT_MAX;
	solAllMpiProcesses[1] = INT_MAX;
	solAllMpiProcesses[2] = INT_MAX;

	if(mpi_world_rank == 0)
	{
		for(int i = 0; i < mpi_world_size; i++)
		{
			if(scorePerMpiProcess[i] < scoreAllMpiProcesses)
			{
				scoreAllMpiProcesses = scorePerMpiProcess[i];
				solAllMpiProcesses[0] = snp_map[solPerMpiProcess[i * 3 + 0]];
				solAllMpiProcesses[1] = snp_map[solPerMpiProcess[i * 3 + 1]];
				solAllMpiProcesses[2] = snp_map[solPerMpiProcess[i * 3 + 2]];
			}
		}
	}

	*bestScore_output = scoreAllMpiProcesses;
	bestComb_output[0] = solAllMpiProcesses[0];
	bestComb_output[1] = solAllMpiProcesses[1];
	bestComb_output[2] = solAllMpiProcesses[2];

}
