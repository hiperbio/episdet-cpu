/**
 *
 * episdet-cpu.cpp: epistasis detection leveraging parallelism at all scales on CPU-based systems
 *
 * High-Performance Computing Architectures and Systems (HPCAS) Group, INESC-ID

 * Contact: Ricardo Nobre <ricardo.nobre@inesc-id.pt>
 *
 */

#include <math.h>
#include <time.h>                         
#include <vector>
#include <fstream>
#include <sstream>
#include <cstring>
#include <mpi.h>
#include <omp.h>

#include "search.hpp"

unsigned long long n_choose_k(unsigned int n, unsigned int k)
{
	unsigned long long result = 1;			// nC0

	for (unsigned int i = 1; i <= k; i++) {		// nC1 until nCk
		result = result * n / i;			// calculates nC_{i} from nC_{i-1}
		n = n - 1;
	}

	return result;
}

void loadDataset(
		const std::string &filename,
		int *numSamples,
		int *numSnps,
		uint32_t **datasetControls,
		uint32_t **datasetCases,
		int *numControls,
		int *numCases)
{
	std::ifstream file(filename);
	if (!file.is_open()) {
		std::cerr << "Error: Unable to open " << filename << "\n";
		std::exit(EXIT_FAILURE);
	}

	// Reads the header and counts the number of SNPs
	std::string line;
	if (!std::getline(file, line)) {
		std::cerr << "Error: Empty file\n";
		std::exit(EXIT_FAILURE);
	}
	{
		std::istringstream hdr(line);
		std::string tok;
		int tokens = 0;
		while (std::getline(hdr, tok, ',')) ++tokens;
		*numSnps = tokens - 1;
	}

	// Counts the total number of samples and those with phenotype 1, i.e., cases
	int N = 0, p1 = 0;
	while (std::getline(file, line)) {
		if (line.empty()) continue;

		auto pos = line.find_last_of(',');
		if (pos == std::string::npos) continue;

		if (line[pos+1] == '1') ++p1;

		++N;
	}

	*numSamples   = N;
	*numCases = p1;
	*numControls = N - p1;

	file.close();

	// Computes the amount of memory required and allocates it 
	int numPacksCases  = static_cast<int>(std::ceil(p1/32.0));
	int numPacksControls = static_cast<int>(std::ceil((N-p1)/32.0));		
	size_t numPacksCasesSize   = size_t(*numSnps) * numPacksCases  * 2 * sizeof(uint32_t);
	size_t numPacksControlsSize   = size_t(*numSnps) * numPacksControls * 2 * sizeof(uint32_t);

	if (posix_memalign(reinterpret_cast<void**>(datasetCases), 256, numPacksCasesSize) ||
			posix_memalign(reinterpret_cast<void**>(datasetControls), 256, numPacksControlsSize)) {
		std::cerr << "Error: posix_memalign failed\n";
		std::exit(EXIT_FAILURE);
	}
	std::memset(*datasetCases , 0, numPacksCasesSize);
	std::memset(*datasetControls, 0, numPacksControlsSize);

	// Prepares per‐SNP counters
	std::vector<int> samplesProcessed_cases (*numSnps, 0), samplesProcessed_controls (*numSnps, 0);
	std::vector<int> bitpackIdx_cases (*numSnps, -1), bitpackIdx_controls (*numSnps, -1);

	file.open(filename);
	std::getline(file, line);                 // skips the header
	int row = 0;
	while (row < N && std::getline(file, line)) {
		if (line.empty()) continue;
		std::istringstream ss(line);
		std::string tok;

		// Reads SNP genotypes into a small buffer
		std::vector<uint8_t> genotype_buffer(*numSnps);
		for (int i = 0; i < *numSnps; i++) {
			std::getline(ss, tok, ',');
			genotype_buffer[i] = static_cast<uint8_t>(std::stoi(tok));
		}
		// Reads phenotype information
		std::getline(ss, tok);
		bool is_case = (tok == "1");

		// For each SNP, writes into the proper 32‐bit word
		for (int i = 0; i < *numSnps; i++) {
			uint32_t *base = is_case ? *datasetCases : *datasetControls;
			int      numPacks   = is_case ? numPacksCases   : numPacksControls;
			int     &samplesProcessed    = is_case ? samplesProcessed_cases[i] : samplesProcessed_controls[i];
			int     &bitpackIdx    = is_case ? bitpackIdx_cases[i] : bitpackIdx_controls[i];

			if (samplesProcessed % 32 == 0) ++bitpackIdx;

			uint32_t &bitpack_gen0 = base[i*numPacks*2 + bitpackIdx*2 + 0];
			uint32_t &bitpack_gen1 = base[i*numPacks*2 + bitpackIdx*2 + 1];
			bitpack_gen0 <<= 1;
			bitpack_gen1 <<= 1;

			// Inserts bit into first genotype or second genotype bitpack
			if (genotype_buffer[i] < 2) {
				(genotype_buffer[i] == 0 ? bitpack_gen0 : bitpack_gen1) |= 1;
			}
			++samplesProcessed;
		}
		++row;
	}
	file.close();
}

void optimizeGenotypeRepresentation(
		uint32_t* datasetControls,
		uint32_t* datasetCases,
		int numSnps,
		int numControls,
		int numCases) 
{
	int numPacksControls = static_cast<int>(std::ceil(numControls / 32.0));
	int numPacksCases    = static_cast<int>(std::ceil(numCases / 32.0));

	// Masks to ensure padding bits are not flipped
	uint32_t maskControls = (numControls % 32 == 0) ? 0xFFFFFFFF : (1u << (numControls % 32)) - 1;
	uint32_t maskCases    = (numCases % 32 == 0)    ? 0xFFFFFFFF : (1u << (numCases % 32)) - 1;

	for (int i = 0; i < numSnps; ++i) {

		// Counts occurrences of genotype 0 and genotype 1
		uint32_t count0 = 0, count1 = 0;
		for (int b = 0; b < numPacksControls; ++b) {
			count0 += __builtin_popcount(datasetControls[i * numPacksControls * 2 + b * 2 + 0]);
			count1 += __builtin_popcount(datasetControls[i * numPacksControls * 2 + b * 2 + 1]);
		}
		for (int b = 0; b < numPacksCases; ++b) {
			count0 += __builtin_popcount(datasetCases[i * numPacksCases * 2 + b * 2 + 0]);
			count1 += __builtin_popcount(datasetCases[i * numPacksCases * 2 + b * 2 + 1]);
		}
		uint32_t count2 = (numControls + numCases) - (count0 + count1);

		if ((count2 >= count0) && (count2 >= count1)) {
			// Genotype 2 is the most frequent

			if (count0 > count1) {
				// Genotype 0 is more frequent than genotype 1

				for (int b = 0; b < numPacksControls; ++b) {
					std::swap(datasetControls[i * numPacksControls * 2 + b * 2 + 0], datasetControls[i * numPacksControls * 2 + b * 2 + 1]);
				}
				for (int b = 0; b < numPacksCases; ++b) {
					std::swap(datasetCases[i * numPacksCases * 2 + b * 2 + 0], datasetCases[i * numPacksCases * 2 + b * 2 + 1]);
				}
			}
		} 
		else if ((count0 >= count1) && (count0 >= count2)) {
			// Genotype 0 is the most frequent

			bool gen1_is_smaller = (count1 <= count2);

			auto transform = [&](uint32_t* data, int packs, uint32_t mask) {
				for (int b = 0; b < packs; ++b) {
					uint32_t gen0 = data[i * packs * 2 + b * 2 + 0];
					uint32_t gen1 = data[i * packs * 2 + b * 2 + 1];
					uint32_t m = (b == packs - 1) ? mask : 0xFFFFFFFF;
					uint32_t gen2 = (~(gen0 | gen1)) & m;

					// Stores genotypes 1 and 2 according to their counts
					data[i * packs * 2 + b * 2 + 0] = gen1_is_smaller ? gen1 : gen2;
					data[i * packs * 2 + b * 2 + 1] = gen1_is_smaller ? gen2 : gen1;
				}
			};
			transform(datasetControls, numPacksControls, maskControls);
			transform(datasetCases, numPacksCases, maskCases);
		} 
		else {
			// Genotype 1 is the most frequent

			bool gen0_is_smaller = (count0 <= count2);

			auto transform = [&](uint32_t* data, int packs, uint32_t mask) {
				for (int b = 0; b < packs; ++b) {
					uint32_t gen0 = data[i * packs * 2 + b * 2 + 0];
					uint32_t gen1 = data[i * packs * 2 + b * 2 + 1];
					uint32_t m = (b == packs - 1) ? mask : 0xFFFFFFFF;
					uint32_t gen2 = (~(gen0 | gen1)) & m;

					// Stores genotypes 0 and 2 according to their counts
					data[i * packs * 2 + b * 2 + 0] = gen0_is_smaller ? gen0 : gen2;
					data[i * packs * 2 + b * 2 + 1] = gen0_is_smaller ? gen2 : gen0;
				}
			};
			transform(datasetControls, numPacksControls, maskControls);
			transform(datasetCases, numPacksCases, maskCases);
		}
	}
}


typedef struct {
	int      idx;
	uint32_t count;
} snp_info_t;

static int cmp_snp_info(const void* a, const void* b) {
	auto sa = static_cast<const snp_info_t*>(a);
	auto sb = static_cast<const snp_info_t*>(b);
	return (sa->count < sb->count) ? -1 : (sa->count > sb->count) ? +1 : 0;
}

void reorderSnpsBasedOnGenotypeCounts(
		const uint32_t* datasetControls,
		const uint32_t* datasetCases,
		int numSnps,
		int numSamples,
		int numControls,
		int numCases,
		uint32_t** datasetControls_reordered,
		uint32_t** datasetCases_reordered,
		int**     out_snp_map
		) {

	int numPacksControls   = static_cast<int>(std::ceil(double(numControls)  / 32.0));
	int numPacksCases    = static_cast<int>(std::ceil(double(numCases) / 32.0));
	int numSnpsPadded = ceil(((float) numSnps) / B_SIZE) * B_SIZE;
	size_t numBytesControls = size_t(numSnpsPadded) * numPacksControls * 2 * sizeof(uint32_t);
	size_t numBytesCases = size_t(numSnpsPadded) * numPacksCases  * 2 * sizeof(uint32_t);

	// Allocates memory for the reordered dataset
	if ( posix_memalign(reinterpret_cast<void**>(datasetControls_reordered), 256, numBytesControls) != 0
		|| posix_memalign(reinterpret_cast<void**>(datasetCases_reordered),  256, numBytesCases) != 0
	   ) {
		free(*datasetControls_reordered);
		free(*datasetCases_reordered);
		*datasetControls_reordered = *datasetCases_reordered = nullptr;
		*out_snp_map = nullptr;
		return;
	}

	// Allocates and fills array with the per-SNP combined count of the represented genotypes
	snp_info_t* infos = static_cast<snp_info_t*>(malloc(numSnps * sizeof(snp_info_t)));
	if (!infos) {
		free(*datasetControls_reordered);
		free(*datasetCases_reordered);
		*datasetControls_reordered = *datasetCases_reordered = nullptr;
		*out_snp_map = nullptr;
		return;
	}
	for (int i = 0; i < numSnps; ++i) {
		uint32_t cnt = 0;
		// Counts the occurrences in controls of the represented genotypes
		for (int b = 0; b < numPacksControls; ++b) {
			uint32_t firstGenotype = datasetControls[i*numPacksControls*2 + b*2 + 0];
			uint32_t secondGenotype = datasetControls[i*numPacksControls*2 + b*2 + 1];
			cnt += __builtin_popcount(firstGenotype) + __builtin_popcount(secondGenotype);
		}
		// Counts the occurrences in cases of the represented genotypes
		for (int b = 0; b < numPacksCases; ++b) {
			uint32_t firstGenotype = datasetCases[i*numPacksCases*2 + b*2 + 0];
			uint32_t secondGenotype = datasetCases[i*numPacksCases*2 + b*2 + 1];
			cnt += __builtin_popcount(firstGenotype) + __builtin_popcount(secondGenotype);
		}
		infos[i].idx   = i;
		infos[i].count = cnt;
	}

	// Sorts in ascending order based on the per-SNP combined count of represented genotypes
	qsort(infos, numSnps, sizeof(snp_info_t), cmp_snp_info);

	// Allocates SNP mapping array
	int* map = static_cast<int*>(malloc(numSnps * sizeof(int)));
	if (!map) {
		free(infos);
		free(*datasetControls_reordered);
		free(*datasetCases_reordered);
		*datasetControls_reordered = *datasetCases_reordered = nullptr;
		*out_snp_map = nullptr;
		return;
	}

	// Fills the mapping array and copies data in sorted order 
	for (int new_i = 0; new_i < numSnps; ++new_i) {

		int original_i = infos[new_i].idx;
		map[new_i] = original_i;

		memcpy(
				&(*datasetControls_reordered)[new_i*numPacksControls*2],
				&datasetControls   [original_i*numPacksControls*2],
				numPacksControls*2*sizeof(uint32_t)
		      );

		memcpy(
				&(*datasetCases_reordered)[new_i*numPacksCases*2],
				&datasetCases     [original_i*numPacksCases*2],
				numPacksCases*2*sizeof(uint32_t)
		      );
	}

	// Hands back the mapping array
	*out_snp_map = map;
	free(infos);
}

int main(int argc, char **argv)
{

	struct timespec t_start, t_end;
	
	char* datasetFilePath = argv[1];
	uint32_t *datasetControls, *datasetCases;

	int numSnps, numSamples;
	int numControls, numCases;

	uint32_t *datasetControls_reordered, *datasetCases_reordered;
	int *snp_map;
	
	float bestScore;
        int bestComb[3];
                
        int mpi_world_size, mpi_world_rank;

	pthread_t pthread_id;
		
	int provided;
	MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
	
	if (provided < MPI_THREAD_MULTIPLE) {
		fprintf(stderr, "MPI implementation being used does not provide MPI_THREAD_MULTIPLE\n");
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	// Gets the number of processes
	MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);

	// Gets the rank of the process
	MPI_Comm_rank(MPI_COMM_WORLD, &mpi_world_rank);

	// Gets the name of the processor
	char processor_name[MPI_MAX_PROCESSOR_NAME];
	int name_len;
	MPI_Get_processor_name(processor_name, &name_len);

        if(mpi_world_rank == 0)
        {	
        	printf("Using %d MPI processes.\n", mpi_world_size);
        }
        
        MPI_Barrier(MPI_COMM_WORLD);

	// Prints hello world message
	printf("Hello world from processor %s, rank %d out of %d processors\n", processor_name, mpi_world_rank, mpi_world_size);

	// Loads the dataset from CSV
	loadDataset(datasetFilePath, &numSamples, &numSnps, &datasetControls, &datasetCases, &numControls, &numCases);
	
        if(mpi_world_rank == 0)
        {
		printf("numSnps: %d, numSamples: %d\n", numSnps, numSamples);
		printf("numControls: %d, numCases: %d\n", numControls, numCases);
        }
	
	// Rearanges per-SNP dataset representation prioritizing low-count base genotypes
	optimizeGenotypeRepresentation(datasetControls, datasetCases, numSnps, numControls, numCases); 
                
	// Reorders SNPs based on the combined counts of the two least frequent genotypes
	reorderSnpsBasedOnGenotypeCounts(datasetControls, datasetCases, numSnps, numSamples, numControls, numCases, &datasetControls_reordered, &datasetCases_reordered, &snp_map);

	std::free(datasetControls);
	std::free(datasetCases);

	__attribute__((aligned(256))) float lgammaTable[(numSamples + 2)];

	// Constructs lgamma lookup table
	for(int i = 1; i < (numSamples + 2); i++) {
		lgammaTable[i - 1] = lgamma((double)i);
	}

	__attribute__((aligned(256))) float partialScoresTable[MAX_COUNT * MAX_COUNT];

	// Constructs partial scores lookup table
	for(int count_i=0; count_i < MAX_COUNT; count_i++) {
		for(int count_j=0; count_j < MAX_COUNT; count_j++) {

			partialScoresTable[count_i* MAX_COUNT + count_j] = lgammaTable[count_i + count_j + 1] - lgammaTable[count_i] - lgammaTable[count_j];
		}
	}	

	// Waits until all nodes are ready
	MPI_Barrier(MPI_COMM_WORLD);                  

	// Starts measuring time
	clock_gettime(CLOCK_MONOTONIC, &t_start);

	// Launches the coordinator thread on rank 0
	if (mpi_world_rank == 0)
	{	
		int numSNPsWithPadding = ((int) ((numSnps + B_SIZE - 1) / B_SIZE)) * B_SIZE; 	
		pthread_create(&pthread_id, NULL, epistasisDetectionSearch_coordinator, &numSNPsWithPadding);
	}

	epistasisDetectionSearch_worker(datasetControls_reordered, datasetCases_reordered, numControls, numCases, numSnps, numSamples, lgammaTable, partialScoresTable, snp_map, &bestScore, bestComb);

	// Joins the coordinator thread
	if (mpi_world_rank == 0)
	{
		pthread_join(pthread_id, NULL); 
	}

	// MPI ranks wait until all have reached this point
	MPI_Barrier(MPI_COMM_WORLD);                  

	// Stops measuring time
	clock_gettime(CLOCK_MONOTONIC, &t_end);

	MPI_Finalize();

	if (mpi_world_rank == 0)
	{
		unsigned long long numCombinations = n_choose_k(numSnps, 3);
	
		printf("{SNP_X_i, SNP_Y_i, SNP_Z_i}: SCORE\t->\t{%d, %d, %d}: %f\n", bestComb[0], bestComb[1], bestComb[2], bestScore);

		double searchTime = ((t_end.tv_sec + ((double) t_end.tv_nsec / 1000000000)) - (t_start.tv_sec + ((double) t_start.tv_nsec / 1000000000)));
		printf("Wall-clock time: %f seconds\n", searchTime);
		
		printf("Num. unique sets per sec. (scaled to sample size): %lf x 10^12\n", ((double)numCombinations) / searchTime * ((double) numSamples) / ((double) 1000000000000));
	}

	std::free(datasetControls_reordered);
	std::free(datasetCases_reordered);

	return 0;
}
